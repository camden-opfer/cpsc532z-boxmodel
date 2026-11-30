# cpsc532z-boxmodel

This repository contains a group of Python scripts used to create climate box model output, train a PINN to replicate it, and run that PINN. The goal of this is to create a fast surrogate model that can determine the habitability of exoplanets based on stellar radiation, planet size, land-to-ocean ratio, and atmospheric composition.

## Box Model

![A cartoon depicting fluxes of heat and moisture used by the box model](etc/fluxCartoon.png "Box Model Fluxes")

TODO Write out nice equations describing model


## PINN

The physics-informed neural network (PINN) was originally proposed in [[Raissi+ 2019]](https://doi.org/10.1016/j.jcp.2018.10.045). In this implementation, there are nodes representing the temperature and moisture content of the atmosphere, land, and ocean.

The PINN is trained on input and output pairs of the original model created with randomized metaparameters (stellar radiation, planet size, etc.) and input data. This means this is a versatile model prepared to model exotic planets, not just Earth-like ones.

Once trained, the PINN can be run to equilibrium to determine habitability metrics like mean temperature and atmospheric humidity.