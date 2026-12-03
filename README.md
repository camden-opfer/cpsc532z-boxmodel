# cpsc532z-boxmodel

This repository contains a group of Python scripts used to create climate box model output, train a PINN to replicate it, and run that PINN. The goal of this is to create a fast surrogate model that can determine the habitability of exoplanets based on stellar radiation, planet size, land-to-ocean ratio, and atmospheric composition. There are billions of exoplanets out there, so it's useful to have a **rapid** way of assessing if they are realistically habitable.

## Box Model
![A cartoon depicting fluxes of heat and moisture used by the box model](etc/fluxCartoon.png "Box Model Fluxes")

The surface energy budget includes outgoing longwave radiation $(F = \sigma T^4)$, sensible heat flux $(Q_H = L_vC_p \rho C_E u_{ref} (T_{surf} - T_{ref}) \text{ with } C_H = 1.5\cdot 10^{-3}, u_{ref} = 5ms^{-1})$, latent heat flux from evaporation $(Q_L = C_p \rho \beta C_H u_{ref} (q_{sat} - q_{ref}) \text{ with } \beta_{lnd} = 0.001, \beta_{ocn} = 0.98)$, and incoming radiative fluxes from stellar and atmospheric emissions. The land and ocean each have their own albedo values for stellar radiation, which are applied based on the proportion of the surface they cover.

The $\text{CO}_2$ and water vapour of each layer of the atmosphere are fed to the Hitran database, along with the layer's mean temperature, mean pressure, and thickness, to determine absorptivity of each spectrum of light passing through it (stellar, terrestrial, from other layers of the atmosphere). Radiation is emitted following $(F = \sigma T^4)$ both up and downwards by each layer. The surface is assumed to be a perfect blackbody, so there is no reflection of atmosphere-based radiation. Stellar radiation, however, may be reflected, so the flux into each layer includes both up- and down-welling radiation.

Atmospheric moisture is parameterized by the power relation to pressure, $Q(P) = Q_{ref}\left(\frac{P}{P_{ref}}\right)^{\lambda}$ with $\lambda = 1$, so that only $Q_{surf}$ is needed to form a full profile of moisture for use in radiation absorption calculations. The total mass of moisture in the atmosphere is then $W = Q_{tot} = \frac{Q_{surf} P_{surf}}{g(\lambda + 1)}$. The net amount of evaporation and precipitation is used to modulate this value over time. Evaporation is found with $E = \frac{Q_H}{L_v}$ and precipitation is parameterized as $P = \frac{\max(W - r_c W^\star)}{\tau_c}$ with $r_c=0.7$, $\tau_c = 43200$, and $W^\star = \frac{1}{g} \int_{surf}^{TOA} q^\star dP$. Though there are quite simple parameterizations for the latent heat flux associated with precipitation, it tends to be minimal.

The following metaparameters can be used to represent a diverse set of exoplanets: Stellar radiation (intensity and blackbody temperature), planet size (radius and mass, from with surface gravity and area are derived), fraction of the surface which is ocean, atmospheric composition (for now, only $\text{CO}_2$ concentration, but could easily add ozone, methane, etc.), and surface pressure as a measure of atmospheric mass. Each timestep iterates the surface and atmosphere's state, including atmospheric moisture and the temperature of the ocean, the land, and each atmospheric layer.

## PINN
The physics-informed neural network (PINN) was originally proposed in [[Raissi+ 2019]](https://doi.org/10.1016/j.jcp.2018.10.045). In this implementation, there are nodes representing the temperature and moisture content of the atmosphere, land, and ocean.

The PINN is trained on input and output pairs of the original model created with randomized metaparameters (stellar radiation, planet size, etc.) and input data. This means this is a versatile model prepared to model exotic planets, not just Earth-like ones.

Once trained, the PINN can be run to equilibrium to determine habitability metrics like mean temperature and atmospheric humidity.