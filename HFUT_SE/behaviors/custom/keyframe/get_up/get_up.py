"""
RoboCup 3D 起立行为 — GetUp Behavior.

当机器人倒地时自动选择并执行对应的起立关键帧序列。
支持:
- 正面着地 (get_up_front) 和 后背着地 (get_up_back) 两种起立方式
- 基于加速度计和陀螺仪的倒地检测与起立策略选择
- CMA-ES 优化模式的性能数据收集
- 起立后的平衡过渡

CMA-ES 优化集成:
  该模块可以工作在 "优化模式" 下, 收集每次起立尝试的详细性能数据
  (FitnessResult), 供 CMA-ES 优化器使用。在正常比赛模式下不会产生额外开销。

作者: HFUT_SE Team
"""

from collections import deque
import logging
import os

from behaviors.behavior import Behavior
from behaviors.custom.keyframe.keyframe import KeyframeSkill

logger = logging.getLogger(__name__)


class GetUp(Behavior):
    """机器人起立行为。

    状态机流程:
      FALLEN → SETTLING (等待稳定) → CHOSEN (选择策略) →
      EXECUTING (执行关键帧) → STANDING (起立成功) → DONE

    配置常量:
      STABILITY_THRESHOLD_CYCLES: 判定机器人稳定所需的连续周期数
      UPRIGHT_THRESHOLD_CYCLES: 确认完全站立所需的连续周期数
      MAX_SETTLE_TIME: 倒地后等待稳定的最大时间
      NEUTRAL_EXECUTION_TIME: 起立后执行 Neutral 平衡策略的时间
      UPRIGHT_HEIGHT: 判定为站立的最低躯干高度 (米)
    """

    # —— 配置常量 ———————————————————————————————————————————————
    STABILITY_THRESHOLD_CYCLES: int = 3
    UPRIGHT_THRESHOLD_CYCLES: int = 6
    MAX_SETTLE_TIME: float = 1.0
    NEUTRAL_EXECUTION_TIME: float = 1.0
    MAX_GYRO_FOR_SELECTION: float = 2.5
    MAX_GYRO_FOR_COMPLETION: float = 6.0
    FALL_ACCELERATION_THRESHOLD: float = 5.0
    UPRIGHT_HEIGHT: float = 0.38

    # —— 优化模式配置 —————————————————————————————————————————————
    # 设置为 True 可启用性能数据收集 (供 CMA-ES 使用)
    COLLECT_PERFORMANCE_DATA: bool = False

    def __init__(self, agent):
        super().__init__(agent)

        # — 加载关键帧技能 ———————————————————————————————————————
        self.get_up_front = KeyframeSkill(
            agent=agent,
            file=os.path.join(os.path.dirname(__file__), "get_up_front.yaml"),
        )
        self.get_up_back = KeyframeSkill(
            agent=agent,
            file=os.path.join(os.path.dirname(__file__), "get_up_back.yaml"),
        )

        # — 性能数据收集 (CMA-ES 优化用) ——————————————————————————
        self._perf_data: dict = {}
        self._init_perf_data()

    # =========================================================================
    # 性能数据收集 (CMA-ES 优化接口)
    # =========================================================================

    def _init_perf_data(self):
        """初始化/重置性能数据。"""
        self._perf_data = {
            "start_time": 0.0,
            "end_time": None,
            "success": False,
            "max_height": 0.0,
            "final_height": 0.0,
            "final_gyro": 0.0,
            "max_torque": 0.0,
            "energy_estimate": 0.0,
            "fall_count": 0,
            "get_up_type_used": "unknown",
            "num_attempts": 0,
            # 详细的逐帧追踪
            "frame_times": [],         # 每帧实际执行时间
            "height_history": [],       # 躯干高度随时间变化
            "gyro_history": [],         # 陀螺仪随时间变化
            "joint_torque_history": [], # 力矩随时间变化
        }

    def get_performance_data(self):
        """返回 CMA-ES 所需的 FitnessResult 兼容字典。

        在起立完成（成功或失败）后调用此方法获取评估数据。
        """
        try:
            from behaviors.custom.keyframe.get_up.cmaes_optimizer import FitnessResult
        except ImportError:
            # 如果 optimizer 不可用, 返回普通字典
            return dict(self._perf_data)

        return FitnessResult(
            success=self._perf_data["success"],
            time_to_stand=(
                (self._perf_data["end_time"] - self._perf_data["start_time"])
                if self._perf_data["end_time"] is not None
                else float("inf")
            ),
            max_height=self._perf_data["max_height"],
            final_height=self._perf_data["final_height"],
            final_gyro=self._perf_data["final_gyro"],
            max_torque=self._perf_data["max_torque"],
            energy=self._perf_data["energy_estimate"],
            fall_count=self._perf_data["fall_count"],
            extra={
                "num_attempts": self._perf_data["num_attempts"],
                "get_up_type_used": self._perf_data["get_up_type_used"],
            },
        )

    def enable_performance_collection(self, enabled: bool = True):
        """启用/禁用性能数据收集。"""
        self.COLLECT_PERFORMANCE_DATA = enabled
        if enabled:
            self._init_perf_data()

    # =========================================================================
    # 主执行逻辑
    # =========================================================================

    def execute(self, reset, *args, **kwargs):
        robot = self.agent.robot
        world = self.agent.world

        if reset:
            self.neutral_start_time = None
            self.has_get_up = False
            self.gyro_queue = deque(maxlen=self.STABILITY_THRESHOLD_CYCLES)
            self.upright_queue = deque(maxlen=self.UPRIGHT_THRESHOLD_CYCLES)
            self.selection_start_time = world.server_time
            self.chosen_get_up = None
            self.should_reset_get_up = True

            # 重置性能数据
            if self.COLLECT_PERFORMANCE_DATA:
                self._init_perf_data()
                self._perf_data["start_time"] = world.server_time
                self._perf_data["num_attempts"] += 1

        # —— 性能追踪: 记录高度和陀螺仪历史 ————————————————————————
        if self.COLLECT_PERFORMANCE_DATA:
            current_height = world.global_position[2]
            self._perf_data["max_height"] = max(
                self._perf_data["max_height"], current_height
            )
            self._perf_data["height_history"].append(
                (world.server_time, current_height)
            )
            self._perf_data["gyro_history"].append(
                (world.server_time, max(abs(robot.gyroscope)))
            )
            # 追踪最大力矩
            if hasattr(robot, 'joint_torques'):
                max_t = max(abs(t) for t in robot.joint_torques.values())
                self._perf_data["max_torque"] = max(
                    self._perf_data["max_torque"], max_t
                )
                self._perf_data["energy_estimate"] += sum(
                    abs(t) for t in robot.joint_torques.values()
                ) * 0.02  # 假设 ~20ms 控制周期

        # —— 阶段 1: 选择起立策略 ——————————————————————————————————
        if not self.has_get_up:
            if not self.chosen_get_up and self.agent.skills_manager.execute_sub_skill(
                "Neutral", True
            ):
                self.gyro_queue.append(max(abs(robot.gyroscope)))
                stable = (
                    len(self.gyro_queue) == self.STABILITY_THRESHOLD_CYCLES
                    and all(g < self.MAX_GYRO_FOR_SELECTION for g in self.gyro_queue)
                )
                waited_too_long = (
                    world.server_time - self.selection_start_time >= self.MAX_SETTLE_TIME
                )

                if stable or waited_too_long:
                    self.chosen_get_up = self._choose_recovery(robot)

                    if self.COLLECT_PERFORMANCE_DATA:
                        self._perf_data["get_up_type_used"] = (
                            "front" if self.chosen_get_up is self.get_up_front
                            else "back"
                        )

            if self.chosen_get_up:
                self.has_get_up = self.chosen_get_up.execute(
                    reset=self.should_reset_get_up
                )
                self.should_reset_get_up = False

        # —— 阶段 2: 起立后过渡到行走/站立 ——————————————————————————
        else:
            if self.neutral_start_time is None:
                self.neutral_start_time = world.server_time

            neutral_elapsed_time = world.server_time - self.neutral_start_time

            # 如果高度又降低了, 说明起立失败, 重新尝试
            if world.global_position[2] < self.UPRIGHT_HEIGHT:
                if self.COLLECT_PERFORMANCE_DATA:
                    self._perf_data["fall_count"] += 1
                    logger.info(
                        f"[GetUp] 起立后高度下降 ({world.global_position[2]:.3f}m), "
                        f"重新尝试 (第 {self._perf_data['fall_count']} 次回落)"
                    )

                self.has_get_up = False
                self.chosen_get_up = None
                self.should_reset_get_up = True
                self.neutral_start_time = None
                self.gyro_queue.clear()
                return False

            if neutral_elapsed_time < self.NEUTRAL_EXECUTION_TIME:
                self.agent.skills_manager.execute_sub_skill(
                    "Walk",
                    reset=neutral_elapsed_time <= 1e-6,
                    target_2d=(0, 0),
                    is_target_absolute=False,
                )
            else:
                upright = (
                    world.global_position[2] >= self.UPRIGHT_HEIGHT
                    and max(abs(robot.gyroscope)) < self.MAX_GYRO_FOR_COMPLETION
                )
                self.upright_queue.append(upright)

                if (
                    len(self.upright_queue) == self.UPRIGHT_THRESHOLD_CYCLES
                    and all(self.upright_queue)
                ):
                    # —— 起立成功! —————————————————————————————————
                    if self.COLLECT_PERFORMANCE_DATA:
                        self._perf_data["success"] = True
                        self._perf_data["end_time"] = world.server_time
                        self._perf_data["final_height"] = world.global_position[2]
                        self._perf_data["final_gyro"] = max(abs(robot.gyroscope))
                        logger.info(
                            f"[GetUp] 起立成功! "
                            f"耗时: {self._perf_data['end_time'] - self._perf_data['start_time']:.2f}s, "
                            f"类型: {self._perf_data['get_up_type_used']}"
                        )

                    return True

                # 已站立但还不稳定, 继续平衡
                self.agent.skills_manager.execute_sub_skill(
                    "Walk",
                    reset=False,
                    target_2d=(0, 0),
                    is_target_absolute=False,
                )

        return False

    # =========================================================================
    # 策略选择
    # =========================================================================

    def _choose_recovery(self, robot):
        """根据躯干加速度和俯仰角选择对应的起立策略。

        判断逻辑:
          1. 加速度计前向分量: 正→后背着地, 负→正面着地
          2. (备用) 俯仰角: 正→后背着地, 负→正面着地

        当前关键帧是对称的 T1 动作。加速度计前向分量的符号
        是机器人仰卧或俯卧时最可靠的信号。
        对于侧倒, 俯仰角提供了确定性回退, 保证起立不会永远等待。
        """
        forward_acceleration = float(robot.accelerometer[0])
        if forward_acceleration <= -self.FALL_ACCELERATION_THRESHOLD:
            return self.get_up_front
        if forward_acceleration >= self.FALL_ACCELERATION_THRESHOLD:
            return self.get_up_back

        pitch = float(robot.global_orientation_euler[1])
        return self.get_up_front if pitch < 0.0 else self.get_up_back

    # =========================================================================
    # 状态查询
    # =========================================================================

    def is_ready(self, *args):
        """当世界模型报告机器人倒地时激活此行为。"""
        return self.agent.world.is_fallen()

    def is_getting_up(self) -> bool:
        """机器人当前是否正在执行起立动作。"""
        return not self.has_get_up or self.neutral_start_time is None

    def get_chosen_type(self) -> str:
        """返回当前选择的起立类型 ('front', 'back', 或 'unknown')。"""
        if self.chosen_get_up is self.get_up_front:
            return "front"
        elif self.chosen_get_up is self.get_up_back:
            return "back"
        return "unknown"
