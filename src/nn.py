"""
Created: November 2026 by Camden Opfer

Trains on the output of boxModel.py to create a surrogate NN model. Then compares against withheld data to evaluate performance.
"""

import os
import torch

def partitionData(outDir:str, fracTraining:float = 0.3) -> tuple[list[str],list[str]]:
    """
    Randomly partitions the data in outDir so that fracTraining of the files are assigned to training, with the rest being withheld.
    """
    allPaths = os.listdir(outDir)

    # TODO Randomly choose which paths and timesteps to use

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
