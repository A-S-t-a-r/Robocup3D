"""
RoboCup 3D 起立关键帧优化运行器。

该脚本管理完整的 CMA-ES 优化流程:
1. 从现有 YAML 加载初始关键帧
2. 使用 CMA-ES 搜索更好的参数
3. 通过仿真评估每组参数
4. 保存最佳结果并更新 YAML 文件

使用方式:
    # 优化后背着地起立
    python run_optimization.py --type back --generations 200 --popsize 20

    # 优化正面着地起立
    python run_optimization.py --type front --generations 200 --popsize 20

    # 同时优化两种
    python run_optimization.py --type both --generations 200

    # 从检查点恢复
    python run_optimization.py --type back --resume

    # 使用模拟仿真评估（默认）
    python run_optimization.py --type back --mode mock

作者: HFUT_SE Team
"""

import os
import sys
import json
import time
import argparse
import logging
from typing import Dict, Optional, Tuple
from datetime import datetime

import numpy as np
import yaml

# 将父目录加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cmaes_optimizer import (
    CMAESKeyframeOptimizer,
    KeyframeCodec,
    KeyframeParams,
    GetUpParams,
    FitnessResult,
    FileBasedEvaluator,
    create_default_codec,
    load_yaml_as_initial_vector,
    compute_fitness,
    JOINT_BOUNDS,
)

logger = logging.getLogger(__name__)


# =============================================================================
# 仿真集成
# =============================================================================

class SimulationInterface:
    """与 RoboCup 3D 仿真服务器通信的接口。

    通过 TCP socket 或 subprocess 与仿真环境交互,
    发送关键帧参数, 接收运行结果。

    需要根据实际仿真环境配置通信方式。
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 3100,
        sim_script: Optional[str] = None,
    ):
        self.host = host
        self.port = port
        self.sim_script = sim_script

    def run_episode(
        self,
        yaml_path: str,
        get_up_type: str = "back",
        max_duration: float = 15.0,
    ) -> FitnessResult:
        """运行一个仿真回合并收集结果。

        Args:
            yaml_path: 包含关键帧定义的 YAML 文件路径
            get_up_type: "front" 或 "back"
            max_duration: 最大仿真时长 (秒)

        Returns:
            FitnessResult with simulation data
        """
        # 此为基类 — 实际实现取决于仿真通信方式
        # 可能的实现方式:
        #   1. TCP socket 连接到仿真服务器
        #   2. 启动 subprocess 运行仿真
        #   3. 通过文件 I/O 与仿真交换数据
        raise NotImplementedError(
            "请根据仿真环境实现具体的通信逻辑。"
            "可参考 FileBasedEvaluator 了解基于文件的方案。"
        )


class SimulationFitnessEvaluator:
    """将仿真接口包装为 CMA-ES 适应度评估器。"""

    def __init__(
        self,
        sim_interface: SimulationInterface,
        get_up_type: str = "back",
        num_episodes: int = 3,
        yaml_dir: str = "./candidate_yamls",
    ):
        self.sim = sim_interface
        self.get_up_type = get_up_type
        self.num_episodes = num_episodes
        self.yaml_dir = yaml_dir

        os.makedirs(yaml_dir, exist_ok=True)

        self.evaluation_count = 0

    def __call__(self, params: GetUpParams) -> FitnessResult:
        """评估一组参数的适应度 (多次仿真取平均)。"""
        self.evaluation_count += 1
        eval_id = self.evaluation_count

        # 将参数写入 YAML 文件
        from cmaes_optimizer import codec_from_type
        codec = codec_from_type(self.get_up_type)

        yaml_dict = codec.params_to_yaml_dict(params)
        yaml_path = os.path.join(
            self.yaml_dir,
            f"eval_{eval_id:04d}_{self.get_up_type}.yaml",
        )

        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(yaml_dict, f, default_flow_style=False, allow_unicode=True,
                       sort_keys=False)

        # 多次运行仿真取平均
        all_results = []
        for episode in range(self.num_episodes):
            try:
                result = self.sim.run_episode(
                    yaml_path=yaml_path,
                    get_up_type=self.get_up_type,
                )
                all_results.append(result)
            except Exception as e:
                logger.error(f"Episode {episode} 失败: {e}")
                all_results.append(FitnessResult())

        # 计算平均适应度
        avg_result = FitnessResult()
        if all_results:
            avg_result.success = all(r.success for r in all_results)
            avg_result.time_to_stand = np.mean(
                [r.time_to_stand for r in all_results if r.time_to_stand < float("inf")]
            ) if any(r.time_to_stand < float("inf") for r in all_results) else float("inf")
            avg_result.max_height = np.mean([r.max_height for r in all_results])
            avg_result.final_height = np.mean([r.final_height for r in all_results])
            avg_result.final_gyro = np.mean([r.final_gyro for r in all_results])
            avg_result.max_torque = np.mean([r.max_torque for r in all_results])
            avg_result.energy = np.mean([r.energy for r in all_results])
            avg_result.fall_count = int(np.mean([r.fall_count for r in all_results]))

        return avg_result


# =============================================================================
# 优化管道
# =============================================================================

class OptimizationPipeline:
    """完整的优化管道: 管理前端/后端起立的优化流程。"""

    def __init__(
        self,
        base_dir: str = ".",
        get_up_front_yaml: str = "get_up_front.yaml",
        get_up_back_yaml: str = "get_up_back.yaml",
    ):
        self.base_dir = os.path.abspath(base_dir)
        self.get_up_front_yaml = os.path.join(base_dir, get_up_front_yaml)
        self.get_up_back_yaml = os.path.join(base_dir, get_up_back_yaml)

    def optimize(
        self,
        get_up_type: str = "both",
        evaluate_fn=None,
        max_generations: int = 200,
        population_size: int = 20,
        initial_sigma: float = 0.3,
        resume: bool = False,
        verbose: bool = True,
    ) -> Dict[str, Tuple[GetUpParams, float]]:
        """运行优化。

        Args:
            get_up_type: "front", "back", 或 "both"
            evaluate_fn: 适应度评估函数
            max_generations: 最大迭代代数
            population_size: 种群大小
            initial_sigma: CMA-ES 初始步长
            resume: 是否从检查点恢复
            verbose: 详细输出

        Returns:
            {"front": (params, fitness), "back": (params, fitness)}
        """
        results = {}

        types_to_optimize = []
        if get_up_type in ("front", "both"):
            types_to_optimize.append("front")
        if get_up_type in ("back", "both"):
            types_to_optimize.append("back")

        for opt_type in types_to_optimize:
            logger.info(f"{'='*60}")
            logger.info(f"开始优化 get_up_{opt_type}")
            logger.info(f"{'='*60}")

            # 加载现有 YAML 作为初始点
            yaml_path = (
                self.get_up_front_yaml if opt_type == "front"
                else self.get_up_back_yaml
            )

            # 从现有 YAML 检测关键帧数量
            num_keyframes = 5  # 默认值
            if os.path.exists(yaml_path):
                try:
                    with open(yaml_path, "r", encoding="utf-8") as f:
                        existing = yaml.safe_load(f)
                        num_keyframes = len(existing.get("keyframes", []))
                        logger.info(f"从 {yaml_path} 检测到 {num_keyframes} 个关键帧")
                except Exception:
                    pass

            codec = create_default_codec(
                num_keyframes=num_keyframes,
                get_up_type=opt_type,
                optimize_kp=False,
                optimize_kd=False,
            )

            # 从现有 YAML 初始化
            initial_vector = None
            if os.path.exists(yaml_path):
                try:
                    initial_vector = load_yaml_as_initial_vector(yaml_path, codec)
                    logger.info(f"从 {yaml_path} 加载初始参数")
                except Exception as e:
                    logger.warning(f"加载现有 YAML 失败: {e}, 使用默认值")

            # 检查点目录
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            checkpoint_dir = os.path.join(
                self.base_dir, "optimization_checkpoints",
                f"{opt_type}_{timestamp}",
            )

            # 创建优化器
            optimizer = CMAESKeyframeOptimizer(
                codec=codec,
                evaluate_fn=evaluate_fn,
                population_size=population_size,
                initial_sigma=initial_sigma,
                checkpoint_dir=checkpoint_dir,
                name=f"get_up_{opt_type}",
            )

            # 运行优化
            best_params, best_fitness = optimizer.optimize(
                max_generations=max_generations,
                initial_vector=initial_vector,
                resume_from_checkpoint=resume,
                verbose=verbose,
            )

            results[opt_type] = (best_params, best_fitness)

            # 将最佳参数写回 YAML
            output_yaml_path = os.path.join(
                self.base_dir,
                f"get_up_{opt_type}_optimized.yaml",
            )
            yaml_dict = codec.params_to_yaml_dict(best_params)
            with open(output_yaml_path, "w", encoding="utf-8") as f:
                yaml.dump(yaml_dict, f, default_flow_style=False,
                           allow_unicode=True, sort_keys=False)

            logger.info(f"优化后的 YAML 已保存到: {output_yaml_path}")

            # 打印摘要
            summary = optimizer.get_optimization_summary()
            if summary:
                logger.info(f"优化摘要: {json.dumps(summary, indent=2, default=str)}")

        return results


# =============================================================================
# 手工调优工具
# =============================================================================

def analyze_keyframe_quality(params: GetUpParams, get_up_type: str) -> dict:
    """分析关键帧质量，提供诊断信息。"""
    issues = []
    warnings = []

    total_delta = sum(kf.delta for kf in params.keyframes)

    # 检查执行时间
    if total_delta < 1.0:
        issues.append(f"总执行时间过短 ({total_delta:.2f}s), 可能不足以完成起立")
    elif total_delta > 5.0:
        warnings.append(f"总执行时间较长 ({total_delta:.2f}s), 可能影响比赛效率")

    # 检查关节角度是否在合理范围内
    for i, kf in enumerate(params.keyframes):
        for joint, angle in kf.motor_positions.items():
            lo, hi = JOINT_BOUNDS.get(joint, (-180, 180))
            if angle < lo - 5 or angle > hi + 5:
                issues.append(f"帧 {i} {joint}: {angle:.1f}° 超出范围 [{lo}, {hi}]")
            elif abs(angle - lo) < 1 or abs(angle - hi) < 1:
                warnings.append(f"帧 {i} {joint}: {angle:.1f}° 接近边界")

    # 检查连续帧之间的变化
    for i in range(len(params.keyframes) - 1):
        kf_curr = params.keyframes[i]
        kf_next = params.keyframes[i + 1]
        for joint in kf_curr.motor_positions:
            diff = abs(kf_next.motor_positions.get(joint, 0) -
                        kf_curr.motor_positions.get(joint, 0))
            dt = kf_curr.delta
            if dt > 0 and diff / dt > 300:  # 300 deg/s 变化率
                warnings.append(
                    f"帧 {i}→{i+1} {joint}: 变化率 {diff/dt:.0f}°/s 较高"
                )

    return {
        "total_delta": total_delta,
        "num_keyframes": len(params.keyframes),
        "issues": issues,
        "warnings": warnings,
        "is_valid": len(issues) == 0,
    }


def perturb_keyframes(
    params: GetUpParams,
    noise_scale: float = 5.0,
    perturb_prob: float = 0.3,
) -> GetUpParams:
    """对关键帧参数添加随机扰动（用于探索和数据增强）。"""
    import copy
    import random

    new_params = copy.deepcopy(params)

    for kf in new_params.keyframes:
        if random.random() < perturb_prob:
            kf.delta = max(0.05, kf.delta + random.uniform(-0.1, 0.1))

        for joint in kf.motor_positions:
            if random.random() < perturb_prob:
                lo, hi = JOINT_BOUNDS.get(joint, (-180, 180))
                noise = random.gauss(0, noise_scale)
                new_val = kf.motor_positions[joint] + noise
                kf.motor_positions[joint] = max(lo, min(hi, new_val))

    return new_params


# =============================================================================
# 主入口
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="CMA-ES 优化 RoboCup 3D 起立关键帧",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python run_optimization.py --type back --generations 100 --popsize 15
  python run_optimization.py --type front --generations 200
  python run_optimization.py --type both --generations 150 --mode mock
  python run_optimization.py --type back --resume
  python run_optimization.py --analyze get_up_back.yaml
        """,
    )

    parser.add_argument(
        "--type", type=str, default="back",
        choices=["front", "back", "both"],
        help="优化类型: front=正面着地, back=后背着地, both=两者 (默认: back)",
    )
    parser.add_argument(
        "--generations", type=int, default=200,
        help="最大 CMA-ES 代数 (默认: 200)",
    )
    parser.add_argument(
        "--popsize", type=int, default=20,
        help="种群大小 (默认: 20, 建议 10-30)",
    )
    parser.add_argument(
        "--sigma", type=float, default=0.3,
        help="CMA-ES 初始步长 (默认: 0.3)",
    )
    parser.add_argument(
        "--mode", type=str, default="mock",
        choices=["mock", "file", "sim"],
        help="评估模式: mock=模拟函数, file=文件交换, sim=直接仿真 (默认: mock)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="从最近检查点恢复优化",
    )
    parser.add_argument(
        "--analyze", type=str, default=None,
        help="分析指定 YAML 文件的质量",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="输出 YAML 文件路径 (覆盖默认)",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="安静模式 (减少输出)",
    )
    parser.add_argument(
        "--num-keyframes", type=int, default=None,
        help="关键帧数量 (覆盖默认值: front=5, back=5)",
    )

    args = parser.parse_args()

    # 日志配置
    log_level = logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # --analyze 模式
    if args.analyze:
        yaml_path = args.analyze
        if not os.path.isabs(yaml_path):
            yaml_path = os.path.join(base_dir, yaml_path)

        if not os.path.exists(yaml_path):
            print(f"❌ 文件不存在: {yaml_path}")
            return 1

        from cmaes_optimizer import codec_from_type

        # 推测类型
        get_up_type = "back" if "back" in yaml_path else "front"
        codec = codec_from_type(get_up_type)

        with open(yaml_path, "r", encoding="utf-8") as f:
            yaml_dict = yaml.safe_load(f)
        params = codec.yaml_dict_to_params(yaml_dict)

        analysis = analyze_keyframe_quality(params, get_up_type)
        print(f"\n📄 文件分析: {yaml_path}")
        print(f"  类型推测: get_up_{get_up_type}")
        print(f"  关键帧数量: {analysis['num_keyframes']}")
        print(f"  总执行时间: {analysis['total_delta']:.3f}s")
        print(f"  是否有效: {'✅ 是' if analysis['is_valid'] else '❌ 否'}")

        if analysis["issues"]:
            print(f"\n  ❌ 问题 ({len(analysis['issues'])}):")
            for issue in analysis["issues"]:
                print(f"     - {issue}")

        if analysis["warnings"]:
            print(f"\n  ⚠️ 警告 ({len(analysis['warnings'])}):")
            for warning in analysis["warnings"]:
                print(f"     - {warning}")

        if not analysis["issues"] and not analysis["warnings"]:
            print("  ✅ 未发现问题")

        return 0

    # 确定评估函数
    if args.mode == "mock":
        from cmaes_optimizer import _demo_fitness_function
        evaluate_fn = _demo_fitness_function
        print("⚠️  使用模拟评估函数 (仅供测试)")
    elif args.mode == "file":
        evaluator = FileBasedEvaluator(
            yaml_dir=os.path.join(base_dir, "candidate_yamls"),
            result_dir=os.path.join(base_dir, "sim_results"),
        )

        def evaluate_fn(params: GetUpParams) -> FitnessResult:
            return evaluator.evaluate(params, args.type if args.type != "both" else "back")
        print(f"📁 基于文件评估模式: {evaluator.yaml_dir}")
    else:
        print("❌ 直接仿真模式尚未实现 — 请根据实际仿真环境配置 SimulationInterface")
        print("   使用 --mode mock 或 --mode file 进行测试")
        return 1

    # 运行优化
    pipeline = OptimizationPipeline(base_dir=base_dir)

    print(f"\n{'='*60}")
    print(f"CMA-ES 关键帧优化")
    print(f"{'='*60}")
    print(f"  优化类型: {args.type}")
    print(f"  最大代数: {args.generations}")
    print(f"  种群大小: {args.popsize}")
    print(f"  初始步长: {args.sigma}")
    print(f"  评估模式: {args.mode}")
    print(f"  恢复运行: {'是' if args.resume else '否'}")
    print(f"{'='*60}\n")

    start_time = time.time()

    results = pipeline.optimize(
        get_up_type=args.type,
        evaluate_fn=evaluate_fn,
        max_generations=args.generations,
        population_size=args.popsize,
        initial_sigma=args.sigma,
        resume=args.resume,
        verbose=not args.quiet,
    )

    elapsed = time.time() - start_time

    # 输出最终结果
    print(f"\n{'='*60}")
    print(f"✅ 优化完成! 耗时: {elapsed:.1f}s")
    print(f"{'='*60}")

    for opt_type, (best_params, best_fitness) in results.items():
        print(f"\n--- get_up_{opt_type} ---")
        print(f"  最佳适应度: {best_fitness:.4f}")

        if best_params:
            for i, kf in enumerate(best_params.keyframes):
                print(f"  帧 {i}: delta={kf.delta:.4f}s")
                # 只显示关键关节
                key_joints = ["Shoulder_Pitch", "Shoulder_Roll",
                              "Hip_Pitch", "Hip_Roll",
                              "Knee_Pitch", "Ankle_Pitch", "Ankle_Roll"]
                for joint in key_joints:
                    if joint in kf.motor_positions:
                        print(f"    {joint}: {kf.motor_positions[joint]:.2f}°")

    return 0


if __name__ == "__main__":
    sys.exit(main())
