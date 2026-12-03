"""
Created: November 2026 by Camden Opfer

Trains on the output of boxModel.py to create a surrogate NN model. Then compares against withheld data to evaluate performance.
"""

import os
from math import floor
from glob import glob
from time import time
import numpy as np
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from utils import createLogger, log

## Logging Setup
try:
    fileDir = os.path.dirname(__file__)
    logDir = os.path.join(fileDir, '..', 'logs')
except NameError:
    logDir = '..'
logFile = os.path.join(logDir, f'log_nn_{int(time())}.txt')

createLogger(logFile)

# Set up for RNG
SEED = 0

def partitionData(outDir:str, trainName:str, fracSim:float = 0.6, fracTstep:float = 0.8) -> tuple[list[str],list[str]]:
    """
    Randomly partitions the data in outDir so that fracTraining of the files are assigned to training, with the rest being withheld.
    """
    trainDir = os.path.join(outDir, 'train')
    os.makedirs(trainDir, exist_ok=True)
    trainFile = os.path.join(trainDir, f'partition_{trainName}.txt')
    log(f'Partitioning data, recording pairs in {trainFile}')

    with open(trainFile, 'w', encoding='UTF-8') as f:
        f.write('ParamNum, [tstep1, tstep2, ...]\n')

    def writeSimTsteps(paramNum:str, tsteps:list):
        with open(trainFile, 'a', encoding='UTF-8') as f:
            f.write(f'{paramNum}, {tsteps.tolist()}\n')

    rng = np.random.default_rng(SEED)

    stateFiles = np.array(glob('state*.dat', root_dir=outDir)) # Expected to be of the form 'state{paramNum}_{numIters}.dat'
    heads, _, tails = np.strings.partition(stateFiles, '_')
    paramNums = np.strings.lstrip(heads, 'state').astype(int)
    simLengths = np.strings.rstrip(tails, '.dat').astype(int)

    simNum = floor(len(paramNums) * fracSim)
    simInds = rng.choice(len(paramNums), size=simNum, replace=False)
    simInds.sort()

    for simInd in simInds:
        simLength = simLengths[simInd]
        tstepNum = floor(simLength * fracTstep)
        simTsteps = rng.choice(simLength - 1, tstepNum, replace=False)

        paramNum = paramNums[simInd]

        writeSimTsteps(paramNum, simTsteps)

def partitionSolarSystem(outDir:str, trainName:str, fracTstep:float = 0.8):
    """
    Partitions data from Earth, Venus, and Mars into training and validation. Assumes the paramset number 0 corresponds to Earth, and only trains on Earth.
    """
    trainDir = os.path.join(outDir, 'train')
    os.makedirs(trainDir, exist_ok=True)
    trainFile = os.path.join(trainDir, f'partition_{trainName}.txt')
    log(f'Partitioning data, recording pairs in {trainFile}')

    with open(trainFile, 'w', encoding='UTF-8') as f:
        f.write('ParamNum, [tstep1, tstep2, ...]\n')

    def writeSimTsteps(paramNum:str, tsteps:list):
        with open(trainFile, 'a', encoding='UTF-8') as f:
            f.write(f'{paramNum}, {tsteps.tolist()}\n')

    rng = np.random.default_rng(SEED)

    stateFiles = np.array(glob('state*.dat', root_dir=outDir)) # Expected to be of the form 'state{paramNum}_{numIters}.dat'
    stateFiles.sort()
    heads, _, tails = np.strings.partition(stateFiles, '_')
    paramNums = np.strings.lstrip(heads, 'state').astype(int)
    simLengths = np.strings.rstrip(tails, '.dat').astype(int)

    simInds = [0] # Only train on Earth

    for simInd in simInds:
        simLength = simLengths[simInd]
        tstepNum = floor(simLength * fracTstep)
        simTsteps = rng.choice(simLength - 1, tstepNum, replace=False)

        paramNum = paramNums[simInd]

        writeSimTsteps(paramNum, simTsteps)

def readParams(paramFile:str) -> dict:
    """
    Reads in the dictionary of parameters written by writeParams()
    """
    params = {}

    with open(paramFile, 'r', encoding='UTF-8') as f:
        for line in f:
            key, val = line.split(': ')
            params[key] = val

    return params

def readPairs(outDir:str, paramNum:int, pairStarts:list[int]|None = None) -> tuple[dict[str, ], list[ArrayLike]]:
    """
    Reads in the state array for the simulation corresponding to paramNum and subsets it to each of the pairs corresponding to pairStarts. Returns these array subsets as elements of a list
    """
    paramsFile = glob(os.path.join(outDir, f'params{paramNum}.txt'))
    try:
        paramsFile = paramsFile[0]
    except IndexError as e:
        raise FileNotFoundError(f'No file {paramsFile} found') from e

    stateFile = glob(os.path.join(outDir, f'state{paramNum}_*.dat'))
    try:
        stateFile = stateFile[0]
    except IndexError as e:
        raise FileNotFoundError(f'No file {stateFile} found') from e

    params = readParams(paramsFile)
    state = np.loadtxt(stateFile)

    if pairStarts is None:
        pairStarts = list(range(len(state) - 1))

    pairs = [state[0:2]] * len(pairStarts)
    for i, pairStart in enumerate(pairStarts):
        pairs[i] = state[pairStart:pairStart+2]

    return params, pairs

## NN portion derived from Claude response to this prompt, with lots of human debugging later on.
# I have written a climate energy balance model which has boxes for the ocean, land, and four layers of atmosphere. Each have their own temperature, and the total moisture content of the atmosphere is also tracked as a variable. These evolve over time in a physics-based solver based on some fundamental parameters like amount of top of atmosphere insolation, ratio of land to ocean surface area, and atmospheric CO2 concentration.

# I would now like to create a neural network to act as a surrogate for this model. I plan to use 80% of the timesteps of 60% of my simulations as training data. This partitioning of data is carried out by the following function.

# def partitionData(outDir:str, trainName:str, fracSim:float = 0.8, fracTstep:float = 0.6) -> tuple[list[str],list[str]]:
#     """
#     Randomly partitions the data in outDir so that fracTraining of the files are assigned to training, with the rest being withheld.
#     """
#     trainDir = os.path.join(outDir, 'train')
#     os.path.makedirs(trainDir)
#     trainFile = os.path.join(trainDir, f'partition_{trainName}.txt')

#     with open(trainFile, 'w', encoding='UTF-8') as f:
#         f.write('ParamNum, [tstep1, tstep2, ...]')

#     def writeSimTsteps(paramNum:str, tsteps:list):
#         with open(trainFile, 'a', encoding='UTF-8') as f:
#             f.write(f'{paramNum}, {tsteps}')

#     rng = np.random.default_rng()

#     stateFiles = np.array(glob('state*.dat')) # Expected to be of the form 'state{paramNum}_{numIters}.dat'
#     heads, _, tails = np.strings.partition(stateFiles, '_')
#     paramNums = np.strings.lstrip(heads, 'state').astype(int)
#     simLengths = np.strings.rstrip(tails, '.dat').astype(int)

#     sumNum = floor(len(paramNums) * fracSim)
#     simInds = rng.choice(len(paramNums), size=sumNum, replace=False)
#     simInds.sort()

#     for simInd in simInds:
#         simLength = simLengths[simInd]
#         tstepNum = floor(simLength * fracTstep)
#         simTsteps = rng.choice(simLength - 1, tstepNum, replace=False)

#         paramNum = paramNums[simInd]

#         writeSimTsteps(paramNum, simTsteps)

# The following function is currently used to read in the data which will be used for training.

# def readPairs(outDir:str, paramNum:int, pairStarts:list[int]) -> tuple[dict[str, ], list[ArrayLike]]:
#     """
#     Reads in the state array for the simulation corresponding to paramNum and subsets it to each of the pairs corresponding to pairStarts. Returns these array subsets as elements of a list
#     """
#     paramsFile = glob(os.path.join(outDir, f'params{paramNum}*'))
#     try:
#         paramsFile = paramsFile[0]
#     except IndexError as e:
#         raise FileNotFoundError(f'No file {os.path.join(outDir, f'params{paramNum}.txt')} found') from e

#     stateFile = glob(os.path.join(outDir, f'params{paramNum}*'))
#     try:
#         stateFile = stateFile[0]
#     except IndexError as e:
#         raise FileNotFoundError(f'No file {os.path.join(outDir, f'state{paramNum}*.dat')} found') from e

#     params = readParams(paramsFile)
#     state = np.loadtxt(stateFile)

#     pairs = [state[0:2]] * len(pairStarts)
#     for i, pairStart in enumerate(pairStarts):
#         pairs[i] = state[pairStart:pairStart+2]

#     return params, pairs

# Write a Python script that iterates over the saved paramNums and pairs and trains the surrogate model.

## Torch configs
HIDDEN = 256
DEPTH = 4
EPOCHS = 1000 # Was 200
BATCH = 32 # Was 1024
LR = 1e-3
WEIGHT_DECAY = 1e-5
DEVICE = "cpu"

## Data loading
def readPartition(trainFile: str) -> dict[int, list[int]]:
    """Parses lines of the form 'paramNum, [t1, t2, ...]' (header skipped)."""
    entries = {}
    with open(trainFile, encoding="UTF-8") as f:
        next(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            num, rest = line.split(",", 1)
            rest = rest.strip().strip("[]").replace(",", " ")
            entries[int(num)] = [int(t) for t in rest.split()]
    return entries

def allSims(outDir: str) -> dict[int, int]:
    """Maps paramNum -> simLength from 'state{paramNum}_{numIters}.dat'."""
    sims = {}
    for path in glob(os.path.join(outDir, "state*.dat")):
        stem = os.path.basename(path)[len("state"):-len(".dat")]
        num, length = stem.split("_")
        sims[int(num)] = int(length)
    return sims

def paramVector(params: dict) -> np.ndarray:
    """Fixed key order so the vector is consistent across simulations."""
    return np.array([float(params[k]) for k in sorted(params)], dtype=np.float32)

def buildArrays(outDir: str, tstepsBySim: dict[int, list[int]]):
    """Returns X_state (N,S), X_par (N,P), Y_state (N,S)."""
    xs, ps, ys = [], [], []
    for paramNum, starts in tstepsBySim.items():
        if len(starts) == 0:
            continue
        params, pairs = readPairs(outDir, paramNum, starts)
        pairs = np.stack(pairs)                    # (n, 2, S)
        pvec = paramVector(params)
        xs.append(pairs[:, 0])
        ys.append(pairs[:, 1])
        ps.append(np.tile(pvec, (len(pairs), 1)))
    return (np.concatenate(xs).astype(np.float32),
            np.concatenate(ps).astype(np.float32),
            np.concatenate(ys).astype(np.float32))
    # return (np.array(xs, dtype=np.float32),
    #             np.array(ps, dtype=np.float32),
    #             np.array(ys).astype(np.float32))

## Evaluation
def rolloutMetrics(traj: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    """
    traj, truth: (T, S) arrays. Returns per-variable metrics, each of shape (S,).
    """
    err = traj - truth
    rmse = np.sqrt((err ** 2).mean(0))
    rng = truth.max(0) - truth.min(0)
    ssRes = (err ** 2).sum(0)
    ssTot = ((truth - truth.mean(0)) ** 2).sum(0)
    return {
        "RMSE": rmse,
        "NRMSE": rmse / (rng + 1e-12),            # normalised by range of true trajectory
        "MAE": np.abs(err).mean(0),
        "MaxAbsErr": np.abs(err).max(0),
        "R2": 1.0 - ssRes / (ssTot + 1e-12),
        "FinalErr": np.abs(err[-1]),              # drift at end of rollout
    }


def rollout(model, sNorm, pNorm, dNorm, params, x0, nSteps, device):
    """Autoregressive rollout from x0 (shape (S,)); returns (nSteps + 1, S)."""
    pvec = torch.tensor(pNorm(paramVector(params)[None]), device=device)
    x = x0[None].astype(np.float32)
    traj = [x[0]]
    model.eval()
    with torch.no_grad():
        for _ in range(nSteps):
            xn = torch.tensor(sNorm(x), device=device)
            x = x + dNorm.inverse(model(xn, pvec).cpu().numpy())
            traj.append(x[0])
    return np.array(traj)

def saveRollout(outDir: str, tag: str, n: int, traj, truth, sNorm):
    """Saves full pointwise fields: (T, S) arrays for every variable at every timestep."""
    err = traj - truth
    outPath = os.path.join(outDir, "model", f"rollout_{tag}_sim{n}.npz")
    np.savez(outPath,
             pred=traj,
             truth=truth,
             err=err,                            # signed error
             absErr=np.abs(err),
             normErr=err / sNorm.std)            # error in units of training-set std
    return outPath


def plotRollout(path: str, varNames=None):
    d = np.load(path)
    T, S = d["err"].shape
    varNames = varNames or [f"var{i}" for i in range(S)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    im = axes[0].imshow(d["normErr"].T, aspect="auto", cmap="RdBu_r",
                        vmin=-np.abs(d["normErr"]).max(), vmax=np.abs(d["normErr"]).max())
    axes[0].set_yticks(range(S), varNames)
    axes[0].set_xlabel("timestep")
    axes[0].set_title("Error / training std")
    fig.colorbar(im, ax=axes[0])

    for i in range(S):
        axes[1].plot(d["absErr"][:, i], label=varNames[i])
    axes[1].set_xlabel("timestep")
    axes[1].set_ylabel("|error|")
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path.replace(".npz", ".png"), dpi=150)
    plt.close(fig)

## Neural net
class Normalizer:
    def __init__(self, x, eps=1e-8):
        self.mean = x.mean(0)
        self.std = x.std(0) + eps

    def __call__(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean

class Surrogate(nn.Module):
    def __init__(self, nState, nParam, hidden=HIDDEN, depth=DEPTH):
        super().__init__()
        layers, d = [], nState + nParam
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, nState))
        self.net = nn.Sequential(*layers)

    def forward(self, xState, par):
        return self.net(torch.cat([xState, par], dim=-1))

def main(outDir:str, trainName:str):
    log('Initializing PINN')
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    trainFile = os.path.join(outDir, "train", f"partition_{trainName}.txt")
    trainSteps = readPartition(trainFile)
    sims = allSims(outDir)

    # Validation set A: unseen timesteps from training sims
    valStepSteps = {n: sorted(set(range(sims[n] - 1)) - set(t))
                    for n, t in trainSteps.items()}
    # Validation set B: entirely unseen simulations
    heldOutSims = [n for n in sims if n not in trainSteps]
    valSimSteps = {n: list(range(sims[n] - 1)) for n in heldOutSims}

    Xs, Xp, Y = buildArrays(outDir, trainSteps)
    nState, nParam = Xs.shape[1], Xp.shape[1]
    log(f'Train pairs: {len(Xs)} | state vars: {nState} | params: {nParam}')
    log('Normalizing data')

    # Normalisation (fit on training data only). Targets are state *increments*.
    sNorm = Normalizer(Xs)
    pNorm = Normalizer(Xp)
    dNorm = Normalizer(Y - Xs)

    def toTensors(xs, xp, y):
        return (torch.tensor(sNorm(xs)), torch.tensor(pNorm(xp)),
                torch.tensor(dNorm(y - xs)))

    log('Training PINN')

    trainDs = TensorDataset(*toTensors(Xs, Xp, Y))
    trainDl = DataLoader(trainDs, batch_size=BATCH, shuffle=True, drop_last=False)

    valSets = {}
    for name, steps in [("val_tstep", valStepSteps), ("val_sim", valSimSteps)]:
        if steps:
            valSets[name] = [t.to(DEVICE) for t in toTensors(*buildArrays(outDir, steps))]

    model = Surrogate(nState, nParam).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    lossFn = nn.MSELoss()

    best, bestState = np.inf, None
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for xs, xp, dy in trainDl:
            xs, xp, dy = xs.to(DEVICE), xp.to(DEVICE), dy.to(DEVICE)
            opt.zero_grad()
            loss = lossFn(model(xs, xp), dy)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xs)
        sched.step()

        model.eval()
        msg = f"epoch {epoch:4d} | train {total / len(trainDs):.3e}"
        with torch.no_grad():
            for name, (xs, xp, dy) in valSets.items():
                v = lossFn(model(xs, xp), dy).item()
                msg += f" | {name} {v:.3e}"
                if name == "val_sim" and v < best:
                    best = v
                    bestState = {k: t.clone() for k, t in model.state_dict().items()}
        if epoch % 10 == 0:
            log(msg, 'debug')

    if bestState is not None:
        model.load_state_dict(bestState)

    os.makedirs(os.path.join(outDir, "model"), exist_ok=True)
    nnSaveFile = os.path.join(outDir, "model", f"surrogate_{trainName}.pt")
    torch.save({
        "model": model.state_dict(),
        "nState": nState, "nParam": nParam,
        "sNorm": (sNorm.mean, sNorm.std),
        "pNorm": (pNorm.mean, pNorm.std),
        "dNorm": (dNorm.mean, dNorm.std),
    }, nnSaveFile)

    log(f'PINN successfully trained with model parameters saved to {nnSaveFile}')

    # # Autoregressive rollout on a held-out simulation
    # log('Validating against withheld simulations')
    # if heldOutSims:
    #     for n in heldOutSims:
    #         log(f'Evaluating model on held-out sims {n}')
    #         params, pairs = readPairs(outDir, n, list(range(sims[n] - 1)))
    #         truth = np.concatenate([np.stack(pairs)[:, 0], np.stack(pairs)[-1:, 1]])
    #         pvec = torch.tensor(pNorm(paramVector(params)[None]), device=DEVICE)
    #         x = truth[0:1].astype(np.float32)
    #         traj = [x[0]]
    #         model.eval()
    #         with torch.no_grad():
    #             for _ in range(len(truth) - 1):
    #                 xn = torch.tensor(sNorm(x), device=DEVICE)
    #                 dx = dNorm.inverse(model(xn, pvec).cpu().numpy())
    #                 x = x + dx
    #                 traj.append(x[0])
    #         traj = np.array(traj)
    #         rmse = np.sqrt(((traj - truth) ** 2).mean(0))
    #         log(f"Rollout RMSE per variable on held-out sim {n}: {rmse}")

    allMetrics_trained = []
    trainedSims = list(set(sims) - set(heldOutSims))
    for n in trainedSims:
        log(f'Evaluating model on trained sims {n}')
        params, pairs = readPairs(outDir, n)
        pairs = np.stack(pairs)
        truth = np.concatenate([pairs[:, 0], pairs[-1:, 1]])
        traj = rollout(model, sNorm, pNorm, dNorm, params,
                        truth[0], len(truth) - 1, DEVICE)
        log('Finished rolling out the model')
        m = rolloutMetrics(traj, truth)

        path = saveRollout(outDir, trainName + 'trained', n, traj, truth, sNorm)
        plotRollout(path, varNames=["ocean", "land", "atm1", "atm2", "atm3", "atm4", "moisture"])

        allMetrics_trained.append(m)

        if n == 0:
            log(f"\nRollout metrics per variable, sim {n}:")
            np.set_printoptions(precision=3, suppress=False, linewidth=120)
            for k, v in m.items():
                print(f"  {k:10s}", v)

    log(f"\nMean over {len(trainedSims)} sims (averaged over variables):")
    for k in allMetrics_trained[0]:
        vals = np.array([m[k].mean() for m in allMetrics_trained])
        log(f"  {k:10s} mean {vals.mean():.3e} | median {np.median(vals):.3e} | worst {vals.max() if k != 'R2' else vals.min():.3e}")

    allMetrics = []
    for n in heldOutSims:
        log(f'Evaluating model on held-out sim {n}')
        params, pairs = readPairs(outDir, n)
        pairs = np.stack(pairs)
        truth = np.concatenate([pairs[:, 0], pairs[-1:, 1]])
        traj = rollout(model, sNorm, pNorm, dNorm, params,
                        truth[0], len(truth) - 1, DEVICE)
        log('Finished rolling out the model')
        m = rolloutMetrics(traj, truth)

        path = saveRollout(outDir, trainName + 'held-out', n, traj, truth, sNorm)
        plotRollout(path, varNames=["ocean", "land", "atm1", "atm2", "atm3", "atm4", "moisture"])

        allMetrics.append(m)

        if n == 0:
            log(f"\nRollout metrics per variable, sim {n}:")
            np.set_printoptions(precision=3, suppress=False, linewidth=120)
            for k, v in m.items():
                print(f"  {k:10s}", v)

    log(f"\nMean over {len(heldOutSims)} sims (averaged over variables):")
    for k in allMetrics[0]:
        vals = np.array([m[k].mean() for m in allMetrics])
        log(f"  {k:10s} mean {vals.mean():.3e} | median {np.median(vals):.3e} | worst {vals.max() if k != 'R2' else vals.min():.3e}")

if __name__ == "__main__":
    partitionSolarSystem('../cases/solarSystem', 'solarSystem1')
    main('../cases/solarSystem', 'solarSystem1')
