# Design

**Goal:** compare PID, LQR, MPC and a neural-network controller on a simulated 6-DOF arm doing factory pick-and-place with a part of unknown weight.

**Approaches considered:** MuJoCo for physics (chosen: accurate and light) over hand-written dynamics or ROS/Gazebo.
For the AI model, learned inverse dynamics (chosen: trains in under a minute, comparable to model-based control) over reinforcement learning.

**Fairness rules:** same limits, sensors, control rate (200 Hz) and reference path. Every controller has integral action.
LQR and MPC share one cost function. No controller is told the payload.
