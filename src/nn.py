"""
Created: November 2026 by Camden Opfer

Trains on the output of boxModel.py to create a surrogate NN model. Then compares against withheld data to evaluate performance.
"""

import os
from math import floor
from glob import glob
import numpy as np
from numpy.typing import ArrayLike
import torch

def partitionData(outDir:str, trainName:str, fracSim:float = 0.8, fracTstep:float = 0.6) -> tuple[list[str],list[str]]:
    """
    Randomly partitions the data in outDir so that fracTraining of the files are assigned to training, with the rest being withheld.
    """
    trainDir = os.path.join(outDir, 'train')
    os.path.makedirs(trainDir)
    trainFile = os.path.join(trainDir, f'partition_{trainName}.txt')

    with open(trainFile, 'w', encoding='UTF-8') as f:
        f.write('ParamNum, [tstep1, tstep2, ...]')

    def writeSimTsteps(paramNum:str, tsteps:list):
        with open(trainFile, 'a', encoding='UTF-8') as f:
            f.write(f'{paramNum}, {tsteps}')

    rng = np.random.default_rng()

    stateFiles = np.array(glob('state*.dat')) # Expected to be of the form 'state{paramNum}_{numIters}.dat'
    heads, _, tails = np.strings.partition(stateFiles, '_')
    paramNums = np.strings.lstrip(heads, 'state').astype(int)
    simLengths = np.strings.rstrip(tails, '.dat').astype(int)

    sumNum = floor(len(paramNums) * fracSim)
    simInds = rng.choice(len(paramNums), size=sumNum, replace=False)
    simInds.sort()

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

def readPairs(outDir:str, paramNum:int, pairStarts:list[int]) -> tuple[dict[str, ], list[ArrayLike]]:
    """
    Reads in the state array for the simulation corresponding to paramNum and subsets it to each of the pairs corresponding to pairStarts. Returns these array subsets as elements of a list
    """
    paramsFile = glob(os.path.join(outDir, f'params{paramNum}*'))
    try:
        paramsFile = paramsFile[0]
    except IndexError as e:
        raise FileNotFoundError(f'No file {os.path.join(outDir, f'params{paramNum}.txt')} found') from e

    stateFile = glob(os.path.join(outDir, f'params{paramNum}*'))
    try:
        stateFile = stateFile[0]
    except IndexError as e:
        raise FileNotFoundError(f'No file {os.path.join(outDir, f'state{paramNum}*.dat')} found') from e

    params = readParams(paramsFile)
    state = np.loadtxt(stateFile)

    pairs = [state[0:2]] * len(pairStarts)
    for i, pairStart in enumerate(pairStarts):
        pairs[i] = state[pairStart:pairStart+2]

    return params, pairs

def trainNN(dataFiles:list[str], outDir:str) -> torch.nn.Module:
    """
    Takes the input/output pairs decided on by partitionData and writes the weights of the model to an intermediate file. Also returns a torch nn object that can be used to more quickly evaluate performance.
    """
    # TODO Basically do https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html

def evaluateNN(dataFiles:list[str], model:torch.nn.model|None = None, nnWeightFile:str|None = None):
    """
    Applies the neural network to the withheld data and evaluates performance.
    """
    # TODO Again take from https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
