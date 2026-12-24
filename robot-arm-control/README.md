# 6-DOF Robot Arm: PID vs LQR vs MPC vs Neural Network

A simulated six-joint arm (dimensions and masses similar to a UR5e) does factory pick-and-place:
reach down, grab a part of unknown weight, carry it across the cell, set it down and return.

![arm](results/pick_and_place.gif)

## Run it

```bash
pip install -r requirements.txt
python -m arm.train_ai      # train the network
python -m arm.experiments   # tables and plots in results/
python -m arm.animate       # GIF
python -m arm.sensitivity   # tuning check
python -m pytest
```

## Controllers

- **PID**: each joint on its own, no robot model.
- **LQR**: computed torque (cancels gravity and Coriolis forces) plus optimal feedback with integral action.
- **MPC**: same model and cost as LQR, predicts 0.2 s ahead and respects motor limits.
- **AI**: a 2x128 neural network trained on 60,000 simulated samples predicts the torque needed; PID-style feedback corrects the rest.

## Scenarios

| Name | Part | Disturbance |
|---|---|---|
| normal | 0.5 kg | none |
| heavy | 4 kg | none |
| push | 0.5 kg | 0.2 s shove on three joints |
| noise | 0.5 kg | noisy sensors |
| fast | 4 kg | 6x speed, beyond motor limits |

## Results

Average (RMS) tool position error in mm, lower is better:

| Controller | normal | heavy | push | noise | fast |
|---|---|---|---|---|---|
| PID | 2.76 | 5.02 | 3.59 | 2.80 | 33.03 |
| LQR | 3.28 | 6.87 | 5.63 | 3.31 | 30.86 |
| MPC | 3.28 | 6.87 | 5.63 | 3.31 | 32.51 |
| AI (neural net) | 0.52 | 4.12 | 2.37 | 0.62 | 25.21 |

Error at the moment of release, mm:

| Controller | normal | heavy | push | noise | fast |
|---|---|---|---|---|---|
| PID | 0.50 | 0.43 | 0.34 | 0.62 | 18.06 |
| LQR | 0.33 | 0.44 | 0.32 | 0.13 | 27.54 |
| MPC | 0.33 | 0.44 | 0.32 | 0.13 | 27.52 |
| AI (neural net) | 0.04 | 0.38 | 0.26 | 0.38 | 12.70 |

Motor limits exceeded by the command, % of time:

| Controller | normal | heavy | push | noise | fast |
|---|---|---|---|---|---|
| PID | 0.0 | 0.0 | 0.0 | 0.0 | 28.4 |
| LQR | 0.0 | 0.0 | 0.0 | 0.0 | 15.4 |
| MPC | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| AI (neural net) | 0.0 | 0.0 | 0.0 | 0.0 | 25.4 |

Median compute time in the normal scenario: PID, LQR and the network take well under 0.1 ms, MPC just under 1 ms (machine dependent). The control period is 5 ms.

![error](results/error.png)
![summary](results/summary.png)

## What the results mean

These hold for the default gains; see the tuning check below before ranking controllers.

- **The network clearly improves on PID.** Both use the same feedback gains, so the difference is the learned feed-forward.
- **Normal and noisy conditions favour the network**, even against LQR with 10x weights (1.43 mm vs 0.52 mm in `normal`).
- **PID vs LQR depends on tuning.** PID wins with the default gains, LQR with 10x weights wins in every scenario against default PID.
- **LQR and MPC are identical until a motor limit matters.** In `fast`, MPC stays within the limits but does not track better.
- **Integral action matters.** Without it, the 4 kg release error was 28.9 mm for LQR/MPC and 12.1 mm for the network (`results/no_integral.csv`).
- **Nobody handles `fast`.** The move is too quick for these motors.

### Tuning check (`python -m arm.sensitivity`, RMS error in mm)

| Case | normal | heavy | push | noise | fast |
|---|---|---|---|---|---|
| PID, default | 2.76 | 5.02 | 3.59 | 2.80 | 33.03 |
| PID, gains x1.5 | 2.72 | 3.90 | 3.14 | 2.73 | 24.98 |
| LQR, default | 3.28 | 6.87 | 5.63 | 3.31 | 30.86 |
| LQR, weights x10 | 1.43 | 3.02 | 2.53 | 1.47 | 19.21 |
| Network, default | 0.52 | 4.12 | 2.37 | 0.62 | 25.21 |

The network is not the best choice under every tuning. A fair overall ranking needs each controller tuned by the same procedure.
The simulation has no actuator delay or flexibility, so high gains look better here than they may on hardware.

### Friction check

Adding the plant's exact friction formula to LQR (`results/friction_check.csv`) gives 0.76 mm in `normal` and 0.84 mm in `noise`,
so friction explains most of the network's lead there. It explains much less in `heavy` (6.07 mm), `push` (4.97 mm) and `fast` (29.32 mm).
Exact friction values are a best case; on a real arm they must be identified.

## Limitations

- Simulation only; no collisions, joint flexibility, delays or backlash.
- Gains were set by hand, not optimised, so different tuning could change the ranking.
- Noise (10 seeds) and network training (3 seeds) changed little. The network is trained near this task's path and may fail far from it.
- Training data comes from the same simulator used for testing, which flatters the network.
