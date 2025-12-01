# MARLess-SoCC25

## Build with Docker

Simple build and run using Docker.
```sh
sh ./install_marless.sh
```

## Hyper-parameter settings

### Hyperparameters for PPO and MAPPO

| Parameter | **PPO** | **MAPPO** |
|-----------|--------:|----------:|
| Learning rate (MPE) | 0.0005 | 0.0005 |
| Learning rate (SMAC) | 0.0005 | 0.0005 |
| Batch size | 4000 | 4000 |
| SGD iteration (MPE) | 30 | 30 |
| SGD iteration (SMAC) | 10 | 10 |
| Minibatch size (MPE) | 128 | 128 |
| Minibatch size (SMAC) | 512 | 512 |
| Entropy coefficient (MPE) | 0 | 0 |
| Entropy coefficient (SMAC) | 0.001 | 0.001 |
| Clip parameter | 0.3 | 0.3 |
| KL coefficient | 0.2 | 0.2 |
| KL target | 0.01 | 0.01 |
| Critic clip parameter (MPE) | 10 | 10 |
| Critic clip parameter (SMAC) | 20 | 20 |
| Optimizer | Adam | Adam |
| Detection threshold γ (MPE) | 0.1 | 0.1 |
| Detection threshold γ (SMAC) | -1 | -1 |

### Hyperparameters for IQL and VDN

| Parameter | **IQL** | **VDN** |
|-----------|--------:|--------:|
| Learning rate (MPE) | 0.0003 | 0.00003 |
| Learning rate (SMAC) | 0.0005 | 0.0005 |
| Batch size (MPE) | 800 | 800 |
| Batch size (SMAC) | 3840 | 3840 |
| Target update frequency (MPE) | 0.064 | 0.064 |
| Target update frequency (SMAC) | 1.0 | 1.0 |
| Replay buffer size (MPE) | 60000 | 60000 |
| Replay buffer size (SMAC) | 600000 | 600000 |
| Optimizer (MPE) | Adam | Adam |
| Optimizer (SMAC) | RMSProp | RMSProp |
| Detection threshold γ (MPE) | 0.1 | 0.1 |
| Detection threshold γ (SMAC) | -1 | -1 |



