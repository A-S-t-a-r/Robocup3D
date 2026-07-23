"""
CMA-ES 优化器：用于优化 RoboCup 3D 机器人起立关键帧。

使用 CMA-ES (Covariance Matrix Adaptation Evolution Strategy) 算法
搜索最优的关键帧参数（关节角度、时间间隔、PD增益），
使机器人能够从倒地状态成功起立。

作者: HFUT_SE Team
"""

import os
import copy
import time
import pickle
import logging
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass, field

import numpy as np
import yaml

logger = logging.getLogger(__name__)


# =============================================================================
# 常量与配置
# =============================================================================

# 机器人关节名称（可读名称，在 YAML 中使用）
READABLE_JOINT_NAMES: List[str] = [
    "Head_yaw", "Head_pitch",
    "Shoulder_Pitch", "Shoulder_Roll",
    "Elbow_Pitch", "Elbow_Yaw",
    "Waist",
    "Hip_Pitch", "Hip_Roll", "Hip_Yaw",
    "Knee_Pitch",
    "Ankle_Pitch", "Ankle_Roll",
]

# 每个关节的角度范围 (最小值, 最大值) — 单位: 度
JOINT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "Head_yaw":       (-120.0,  120.0),
    "Head_pitch":     (-45.0,    45.0),
    "Shoulder_Pitch": (-120.0,  120.0),
    "Shoulder_Roll":  (-95.0,     5.0),
    "Elbow_Pitch":    (-90.0,     5.0),
    "Elbow_Yaw":      (-180.0,  180.0),
    "Waist":          (-60.0,    60.0),
    "Hip_Pitch":      (-180.0,  200.0),
    "Hip_Roll":       (-180.0,  180.0),
    "Hip_Yaw":        (-180.0,  180.0),
    "Knee_Pitch":     (-180.0,    5.0),
    "Ankle_Pitch":    (-90.0,    90.0),
    "Ankle_Roll":     (-90.0,    90.0),
}

# Delta 范围 (秒)
DELTA_BOUNDS: Tuple[float, float] = (0.05, 2.0)

# KP 范围
KP_BOUNDS: Tuple[float, float] = (10.0, 300.0)

# KD 范围
KD_BOUNDS: Tuple[float, float] = (0.1, 10.0)


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class KeyframeParams:
    """单个关键帧的可优化参数。"""
    motor_positions: Dict[str, float] = field(default_factory=dict)
    delta: float = 0.5
    kp: Optional[float] = None       # None 表示使用全局默认
    kd: Optional[float] = None
    p_gains: Optional[Dict[str, float]] = None
    d_gains: Optional[Dict[str, float]] = None


@dataclass
class GetUpParams:
    """get_up 动作的完整参数集合。"""
    global_kp: float = 75.0
    global_kd: float = 1.0
    symmetry: bool = True
    keyframes: List[KeyframeParams] = field(default_factory=list)


@dataclass
class FitnessResult:
    """模拟评估返回的适应度数据。"""
    success: bool = False
    time_to_stand: float = float("inf")
    max_height: float = 0.0
    final_height: float = 0.0
    final_gyro: float = float("inf")
    max_torque: float = float("inf")
    energy: float = float("inf")
    fall_count: int = 0
    extra: Dict[str, float] = field(default_factory=dict)


# =============================================================================
# 向量 ↔ 关键帧 编解码
# =============================================================================

class KeyframeCodec:
    """在 CMA-ES 参数向量和关键帧 YAML 结构之间进行转换。

    参数向量结构（每帧）:
      [joint_0, joint_1, ..., joint_12, delta, (optional: kp, kd)]
    """

    def __init__(
        self,
        num_keyframes: int,
        optimize_kp: bool = False,
        optimize_kd: bool = False,
        fixed_joints: Optional[List[str]] = None,
        fixed_joint_values: Optional[Dict[str, float]] = None,
    ):
        self.num_keyframes = num_keyframes
        self.optimize_kp = optimize_kp
        self.optimize_kd = optimize_kd

        # 确定哪些关节需要优化
        self.fixed_joints = set(fixed_joints or [])
        self.fixed_joint_values = fixed_joint_values or {}

        self.optimizable_joints = [
            j for j in READABLE_JOINT_NAMES
            if j not in self.fixed_joints
        ]

        # 维度计算
        self.joints_per_frame = len(self.optimizable_joints)
        self.params_per_frame = self.joints_per_frame + 1  # +1 for delta
        if optimize_kp:
            self.params_per_frame += 1
        if optimize_kd:
            self.params_per_frame += 1

        self.total_dim = self.params_per_frame * num_keyframes
        # 全局 kp, kd (2 个参数)
        self.total_dim += 2

        # 构建边界数组
        self._build_bounds()

    def _build_bounds(self):
        """构建 CMA-ES 所需的边界列表。"""
        lowers = []
        uppers = []

        for _ in range(self.num_keyframes):
            # 关节角度
            for joint in self.optimizable_joints:
                lo, hi = JOINT_BOUNDS[joint]
                lowers.append(lo)
                uppers.append(hi)

            # delta
            lowers.append(DELTA_BOUNDS[0])
            uppers.append(DELTA_BOUNDS[1])

            # optional kp
            if self.optimize_kp:
                lowers.append(KP_BOUNDS[0])
                uppers.append(KP_BOUNDS[1])

            # optional kd
            if self.optimize_kd:
                lowers.append(KD_BOUNDS[0])
                uppers.append(KD_BOUNDS[1])

        # 全局 kp
        lowers.append(KP_BOUNDS[0])
        uppers.append(KP_BOUNDS[1])
        # 全局 kd
        lowers.append(KD_BOUNDS[0])
        uppers.append(KD_BOUNDS[1])

        self.lower_bounds = np.array(lowers)
        self.upper_bounds = np.array(uppers)

    def vector_to_params(self, x: np.ndarray) -> GetUpParams:
        """将参数向量转换为 GetUpParams 结构。"""
        params = GetUpParams()
        idx = 0

        for kf_idx in range(self.num_keyframes):
            kf = KeyframeParams()

            # 关节角度
            for joint in self.optimizable_joints:
                kf.motor_positions[joint] = float(x[idx])
                idx += 1

            # 添加固定关节
            for joint in self.fixed_joints:
                if joint in self.fixed_joint_values:
                    kf.motor_positions[joint] = self.fixed_joint_values[joint]
                else:
                    kf.motor_positions[joint] = 0.0

            # delta
            kf.delta = float(x[idx])
            idx += 1

            # optional kp
            if self.optimize_kp:
                kf.kp = float(x[idx])
                idx += 1

            # optional kd
            if self.optimize_kd:
                kf.kd = float(x[idx])
                idx += 1

            params.keyframes.append(kf)

        # 全局增益
        params.global_kp = float(x[idx]); idx += 1
        params.global_kd = float(x[idx]); idx += 1

        return params

    def params_to_vector(self, params: GetUpParams) -> np.ndarray:
        """将 GetUpParams 转换为参数向量。"""
        x = []

        for kf in params.keyframes:
            for joint in self.optimizable_joints:
                x.append(kf.motor_positions.get(joint, 0.0))

            x.append(kf.delta)

            if self.optimize_kp:
                x.append(kf.kp if kf.kp is not None else params.global_kp)

            if self.optimize_kd:
                x.append(kf.kd if kf.kd is not None else params.global_kd)

        x.append(params.global_kp)
        x.append(params.global_kd)

        return np.array(x)

    def params_to_yaml_dict(self, params: GetUpParams) -> dict:
        """将 GetUpParams 转换为可写入 YAML 的字典。"""
        keyframes_list = []
        for kf in params.keyframes:
            kf_dict = {
                "delta": round(kf.delta, 6),
                "motor_positions": {
                    j: round(kf.motor_positions.get(j, 0.0), 3)
                    for j in READABLE_JOINT_NAMES
                },
            }
            if kf.kp is not None:
                kf_dict["kp"] = round(kf.kp, 2)
            if kf.kd is not None:
                kf_dict["kd"] = round(kf.kd, 2)
            if kf.p_gains:
                kf_dict["p_gains"] = {k: round(v, 2) for k, v in kf.p_gains.items()}
            if kf.d_gains:
                kf_dict["d_gains"] = {k: round(v, 2) for k, v in kf.d_gains.items()}

            keyframes_list.append(kf_dict)

        return {
            "symmetry": params.symmetry,
            "kp": round(params.global_kp, 2),
            "kd": round(params.global_kd, 2),
            "keyframes": keyframes_list,
        }

    def yaml_dict_to_params(self, yaml_dict: dict) -> GetUpParams:
        """从 YAML 字典加载参数（用于从已有文件初始化）。"""
        params = GetUpParams(
            global_kp=yaml_dict.get("kp", 75.0),
            global_kd=yaml_dict.get("kd", 1.0),
            symmetry=yaml_dict.get("symmetry", True),
        )

        for kf_raw in yaml_dict.get("keyframes", []):
            kf = KeyframeParams(
                motor_positions=dict(kf_raw.get("motor_positions", {})),
                delta=kf_raw.get("delta", 0.5),
                kp=kf_raw.get("kp"),
                kd=kf_raw.get("kd"),
                p_gains=kf_raw.get("p_gains"),
                d_gains=kf_raw.get("d_gains"),
            )
            params.keyframes.append(kf)

        return params


# =============================================================================
# 适应度函数
# =============================================================================

def compute_fitness(result: FitnessResult) -> float:
    """从模拟结果计算标量适应度值。

    适应度设计原则:
    - 成功起立是首要目标 (基础分 100)
    - 起立越快越好 (时间奖励)
    - 结束后越稳定越好 (陀螺仪惩罚)
    - 能耗越低越好 (能量惩罚)
    - 未成功时: 根据达到的最大高度给予部分分数
    """
    if result.success:
        fitness = 100.0
        # 时间奖励: 越快越好 (time_to_stand 越小, 奖励越大)
        fitness += 20.0 / (result.time_to_stand + 0.5)
        # 稳定性奖励: 最终陀螺仪越小越好
        fitness += 10.0 / (abs(result.final_gyro) + 0.1)
        # 能量效率 (轻微权重)
        fitness -= 0.001 * result.energy
        # 力矩惩罚 (防止过于剧烈的动作)
        fitness -= 0.01 * result.max_torque
    else:
        # 失败时: 根据达到的最大高度给部分分数
        # 这为 CMA-ES 提供了梯度信息
        fitness = result.max_height * 80.0  # max_height ~0.3-0.4m, 目标 0.38m+
        # 额外奖励接近成功的行为
        if result.max_height > 0.25:
            fitness += 10.0
        if result.max_height > 0.30:
            fitness += 10.0
        if result.max_height > 0.35:
            fitness += 10.0
        # 摔倒次数惩罚
        fitness -= result.fall_count * 5.0

    return fitness


# =============================================================================
# CMA-ES 优化器
# =============================================================================

class CMAESKeyframeOptimizer:
    """使用 CMA-ES 优化起立关键帧。

    使用方式:
        # 1. 定义评估函数
        def evaluate(params: GetUpParams) -> FitnessResult:
            # 运行模拟, 返回结果
            ...

        # 2. 创建优化器并运行
        optimizer = CMAESKeyframeOptimizer(
            codec=codec,
            evaluate_fn=evaluate,
            population_size=20,
        )
        best_params, best_fitness = optimizer.optimize(max_generations=200)
    """

    def __init__(
        self,
        codec: KeyframeCodec,
        evaluate_fn: Callable[[GetUpParams], FitnessResult],
        population_size: int = 20,
        initial_sigma: float = 0.3,
        checkpoint_dir: str = "./optimization_checkpoints",
        name: str = "get_up",
    ):
        self.codec = codec
        self.evaluate_fn = evaluate_fn
        self.population_size = population_size
        self.initial_sigma = initial_sigma
        self.checkpoint_dir = checkpoint_dir
        self.name = name

        self.best_params: Optional[GetUpParams] = None
        self.best_fitness: float = -float("inf")
        self.best_vector: Optional[np.ndarray] = None

        self.history: List[Dict[str, Any]] = []

        os.makedirs(checkpoint_dir, exist_ok=True)

    def _clip_to_bounds(self, x: np.ndarray) -> np.ndarray:
        """将向量裁剪到合法范围内。"""
        return np.clip(x, self.codec.lower_bounds, self.codec.upper_bounds)

    def _evaluate_vector(self, x: np.ndarray) -> float:
        """评估单个参数向量的适应度。

        注意: CMA-ES 默认最小化目标函数, 所以我们返回负适应度。
        """
        x_clipped = self._clip_to_bounds(x)
        params = self.codec.vector_to_params(x_clipped)

        try:
            result = self.evaluate_fn(params)
            fitness = compute_fitness(result)
        except Exception as e:
            logger.error(f"评估失败: {e}")
            fitness = -100.0  # 严重惩罚

        # 更新最佳结果
        if fitness > self.best_fitness:
            self.best_fitness = fitness
            self.best_params = params
            self.best_vector = x_clipped.copy()

        # CMA-ES 最小化 -> 返回负适应度
        return -fitness

    def optimize(
        self,
        max_generations: int = 200,
        tolerance: float = 1e-8,
        initial_vector: Optional[np.ndarray] = None,
        resume_from_checkpoint: bool = False,
        verbose: bool = True,
    ) -> Tuple[GetUpParams, float]:
        """运行 CMA-ES 优化。

        Args:
            max_generations: 最大迭代代数
            tolerance: 收敛容差
            initial_vector: 初始参数向量 (None = 使用中点)
            resume_from_checkpoint: 是否从检查点恢复

        Returns:
            (最佳参数, 最佳适应度)
        """
        import cma

        # 初始点: 使用边界中点或提供的向量
        if initial_vector is not None:
            x0 = initial_vector
        elif resume_from_checkpoint:
            loaded = self._load_checkpoint()
            if loaded is not None:
                x0 = loaded
                logger.info(f"从检查点恢复, 最佳适应度: {self.best_fitness:.2f}")
            else:
                x0 = (self.codec.lower_bounds + self.codec.upper_bounds) / 2.0
        else:
            x0 = (self.codec.lower_bounds + self.codec.upper_bounds) / 2.0

        x0 = self._clip_to_bounds(x0)

        # CMA-ES 选项
        opts = {
            "bounds": [self.codec.lower_bounds.tolist(),
                        self.codec.upper_bounds.tolist()],
            "maxiter": max_generations,
            "popsize": self.population_size,
            "tolfun": tolerance,
            "CMA_diagonal": False,
            "verbose": -9 if not verbose else 1,
            "seed": int(time.time() * 1000) % 2**31,
        }

        if verbose:
            logger.info(f"开始 CMA-ES 优化: dim={self.codec.total_dim}, "
                        f"popsize={self.population_size}, "
                        f"max_generations={max_generations}")
            logger.info(f"优化参数数量: {self.codec.total_dim}")
            logger.info(f"可优化关节: {self.codec.optimizable_joints}")

        # 运行 CMA-ES
        es = cma.CMAEvolutionStrategy(x0, self.initial_sigma, opts)

        generation = 0
        while not es.stop():
            solutions = es.ask()
            fitnesses = [self._evaluate_vector(x) for x in solutions]
            es.tell(solutions, fitnesses)
            es.disp()

            generation += 1

            # 保存历史记录
            self.history.append({
                "generation": generation,
                "best_fitness": self.best_fitness,
                "mean_fitness": -float(np.mean(fitnesses)),
                "sigma": float(es.sigma),
            })

            # 每 10 代保存检查点
            if generation % 10 == 0:
                self._save_checkpoint(es, generation)
                if self.best_params:
                    self._save_best_yaml()

            if verbose and generation % 5 == 0:
                logger.info(f"Gen {generation}: best_fitness={self.best_fitness:.4f}, "
                            f"sigma={es.sigma:.4f}")

        # 最终保存
        self._save_checkpoint(es, generation)
        if self.best_params:
            self._save_best_yaml()

        if verbose:
            logger.info(f"优化完成: best_fitness={self.best_fitness:.4f}")
            es.result_pretty()

        return self.best_params, self.best_fitness

    def _save_best_yaml(self):
        """保存当前最佳参数到 YAML 文件。"""
        if self.best_params is None:
            return

        yaml_dict = self.codec.params_to_yaml_dict(self.best_params)
        filepath = os.path.join(self.checkpoint_dir, f"{self.name}_best.yaml")

        with open(filepath, "w", encoding="utf-8") as f:
            yaml.dump(yaml_dict, f, default_flow_style=False, allow_unicode=True,
                       sort_keys=False)

        logger.info(f"最佳参数已保存到: {filepath}")

    def _save_checkpoint(self, es, generation: int):
        """保存优化检查点。"""
        checkpoint = {
            "generation": generation,
            "best_fitness": self.best_fitness,
            "best_vector": self.best_vector.tolist() if self.best_vector is not None else None,
            "history": self.history,
            "es_state": {
                "mean": es.mean.tolist(),
                "sigma": float(es.sigma),
                "C": es.C.tolist() if hasattr(es, 'C') else None,
            },
        }
        filepath = os.path.join(self.checkpoint_dir, f"{self.name}_checkpoint.pkl")
        with open(filepath, "wb") as f:
            pickle.dump(checkpoint, f)

    def _load_checkpoint(self) -> Optional[np.ndarray]:
        """加载检查点，返回均值向量或 None。"""
        filepath = os.path.join(self.checkpoint_dir, f"{self.name}_checkpoint.pkl")
        if not os.path.exists(filepath):
            return None

        try:
            with open(filepath, "rb") as f:
                checkpoint = pickle.load(f)

            self.best_fitness = checkpoint.get("best_fitness", -float("inf"))
            self.history = checkpoint.get("history", [])

            best_vec = checkpoint.get("best_vector")
            if best_vec is not None:
                self.best_vector = np.array(best_vec)
                self.best_params = self.codec.vector_to_params(self.best_vector)

            es_state = checkpoint.get("es_state", {})
            mean = es_state.get("mean")
            if mean is not None:
                return np.array(mean)
        except Exception as e:
            logger.warning(f"加载检查点失败: {e}")

        return None

    def get_optimization_summary(self) -> dict:
        """返回优化过程摘要。"""
        if not self.history:
            return {}

        return {
            "total_generations": len(self.history),
            "initial_fitness": self.history[0]["best_fitness"],
            "final_fitness": self.best_fitness,
            "improvement": self.best_fitness - self.history[0]["best_fitness"],
            "final_sigma": self.history[-1]["sigma"],
            "history": self.history,
        }


# =============================================================================
# 仿真评估接口
# =============================================================================

class SimulationEvaluator:
    """与 RoboCup 3D 仿真环境交互的评估器。

    这是一个抽象接口 — 具体实现需要根据仿真通信方式来完成。
    """

    def evaluate(self, params: GetUpParams, get_up_type: str = "back") -> FitnessResult:
        """评估一组参数的适应度。

        Args:
            params: 关键帧参数
            get_up_type: "front" 或 "back"

        Returns:
            模拟运行后的适应度结果
        """
        raise NotImplementedError("请实现仿真评估逻辑")


class FileBasedEvaluator(SimulationEvaluator):
    """基于文件的评估器: 将 YAML 写出, 等待外部仿真结果。

    工作流程:
    1. 将候选参数写入临时 YAML 文件
    2. 外部仿真进程读取 YAML 并运行
    3. 仿真结果写入结果 JSON 文件
    4. 本评估器读取结果并返回
    """

    def __init__(
        self,
        yaml_dir: str = "./candidate_yamls",
        result_dir: str = "./sim_results",
        timeout: float = 60.0,
    ):
        self.yaml_dir = yaml_dir
        self.result_dir = result_dir
        self.timeout = timeout

        os.makedirs(yaml_dir, exist_ok=True)
        os.makedirs(result_dir, exist_ok=True)

    def evaluate(self, params: GetUpParams, get_up_type: str = "back") -> FitnessResult:
        """写入 YAML, 等待仿真结果文件。"""
        import json
        import uuid

        candidate_id = str(uuid.uuid4())[:8]
        yaml_path = os.path.join(self.yaml_dir, f"candidate_{candidate_id}.yaml")
        result_path = os.path.join(self.result_dir, f"result_{candidate_id}.json")

        # 写出 YAML
        yaml_dict = codec_from_type(get_up_type).params_to_yaml_dict(params)
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(yaml_dict, f, default_flow_style=False)

        # 等待仿真结果
        start_time = time.time()
        while not os.path.exists(result_path):
            if time.time() - start_time > self.timeout:
                logger.warning(f"候选 {candidate_id} 超时")
                return FitnessResult()
            time.sleep(0.5)

        # 读取结果
        try:
            with open(result_path, "r", encoding="utf-8") as f:
                result_dict = json.load(f)
            return FitnessResult(**result_dict)
        except Exception as e:
            logger.error(f"读取结果失败: {e}")
            return FitnessResult()
        finally:
            # 清理临时文件
            if os.path.exists(yaml_path):
                os.remove(yaml_path)
            if os.path.exists(result_path):
                os.remove(result_path)


# =============================================================================
# 工厂函数
# =============================================================================

def create_default_codec(
    num_keyframes: int = 5,
    get_up_type: str = "back",
    optimize_kp: bool = False,
    optimize_kd: bool = False,
) -> KeyframeCodec:
    """创建默认的编解码器。"""
    return KeyframeCodec(
        num_keyframes=num_keyframes,
        optimize_kp=optimize_kp,
        optimize_kd=optimize_kd,
        fixed_joints=["Head_yaw", "Head_pitch"],  # 头部关节通常不需要移动
        fixed_joint_values={"Head_yaw": 0.0, "Head_pitch": 0.0},
    )


def codec_from_type(get_up_type: str) -> KeyframeCodec:
    """根据类型 ('front' / 'back') 创建对应的编解码器。"""
    if get_up_type == "front":
        return create_default_codec(num_keyframes=5, get_up_type="front")
    else:
        return create_default_codec(num_keyframes=5, get_up_type="back")


def load_yaml_as_initial_vector(
    yaml_path: str,
    codec: KeyframeCodec,
) -> np.ndarray:
    """从现有 YAML 文件加载参数作为 CMA-ES 初始向量。"""
    with open(yaml_path, "r", encoding="utf-8") as f:
        yaml_dict = yaml.safe_load(f)

    params = codec.yaml_dict_to_params(yaml_dict)
    return codec.params_to_vector(params)


# =============================================================================
# 测试与示例
# =============================================================================

def _demo_fitness_function(params: GetUpParams) -> FitnessResult:
    """演示用的模拟适应度函数（使用启发式评估）。

    在实际使用中，这将替换为真实的仿真评估。
    """
    total_delta = sum(kf.delta for kf in params.keyframes)

    # 启发式: 较长的执行时间和激进的关节角度更有机会成功
    has_hip_movement = any(
        abs(kf.motor_positions.get("Hip_Pitch", 0)) > 30
        for kf in params.keyframes
    )
    has_knee_movement = any(
        abs(kf.motor_positions.get("Knee_Pitch", 0)) > 30
        for kf in params.keyframes
    )
    has_shoulder_movement = any(
        abs(kf.motor_positions.get("Shoulder_Pitch", 0)) > 30
        for kf in params.keyframes
    )

    # 检查关节是否在合理范围内使用
    angle_penalty = 0.0
    for kf in params.keyframes:
        for joint, angle in kf.motor_positions.items():
            lo, hi = JOINT_BOUNDS.get(joint, (-180, 180))
            if angle < lo or angle > hi:
                angle_penalty += (min(abs(angle - lo), abs(angle - hi))) ** 2

    success = (
        total_delta > 1.0
        and has_hip_movement
        and has_knee_movement
        and has_shoulder_movement
        and angle_penalty < 100
    )

    return FitnessResult(
        success=success,
        time_to_stand=total_delta if success else float("inf"),
        max_height=0.38 if success else 0.15 + 0.05 * total_delta,
        final_height=0.38 if success else 0.1,
        final_gyro=2.0 if success else 10.0,
        max_torque=50.0 if success else 80.0,
        energy=100.0,
        fall_count=0 if success else 1,
    )


if __name__ == "__main__":
    # 简单自测: 运行几代 CMA-ES 优化
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("CMA-ES Keyframe Optimizer - 自测")
    print("=" * 60)

    codec = create_default_codec(num_keyframes=5, get_up_type="back")

    print(f"参数维度: {codec.total_dim}")
    print(f"可优化关节: {codec.optimizable_joints}")
    print(f"固定关节: {codec.fixed_joints}")

    optimizer = CMAESKeyframeOptimizer(
        codec=codec,
        evaluate_fn=_demo_fitness_function,
        population_size=12,
        initial_sigma=0.3,
    )

    best_params, best_fitness = optimizer.optimize(
        max_generations=30,
        verbose=True,
    )

    print(f"\n最佳适应度: {best_fitness:.4f}")
    print(f"关键帧数量: {len(best_params.keyframes)}")
    for i, kf in enumerate(best_params.keyframes):
        print(f"  帧 {i}: delta={kf.delta:.4f}s")
        for joint in ["Shoulder_Pitch", "Hip_Pitch", "Knee_Pitch", "Ankle_Pitch"]:
            angle = kf.motor_positions.get(joint, 0)
            print(f"    {joint}: {angle:.2f}°")

    print("\n优化完成!")
