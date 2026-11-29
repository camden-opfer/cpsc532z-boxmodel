"""
Created: November 2026 by Camden Opfer

A simple box model with one box each for the atmosphere, surface, and land. Parameters are intended to be observable by telescopes, so they include stellar insolation at the TOA of the planet, radius of the exoplanet, and atmospheric composition. While ocean fraction and atmospheric thickness may be hard to measure, they are extremely important to this kind of energy budget model. If applying this model in a exoplanet hunt, it may be worth varying those two variables to see if there's any configuration in which the observable parameters could correspond to a habitable planet.

Assumptions I wish weren't made:
- Fixed, land and ocean albedos
- Ideal gas constant of dry air, which essentially assumes N2 is dominant
"""

# TODO Differentiate between area and absorbtivity

import os
from copy import deepcopy
import functools
import numpy as np
rand = np.random.rand
from numpy.typing import ArrayLike
import hapi

## Model Parameters
# Earth-like parameters
earth_s0 = 1361/4 #W m^-2
earth_sT = 5777 #K Temperature of the Sun
earth_r = 6.371E6 #m Authalic radius of Earth (gives the right surface area), taken from https://link.springer.com/content/pdf/10.1007/s001900050278.pdf
earth_M = 5.972E24 #kg Mass of Earth, taken from https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html
earth_fracOcn = 0.708 #Dimenstionless Fraction of Earth covered in ocean
earth_co2 = 3.9E-4 #kgkg^-1 Atmospheric CO2 concentration (ish)
earth_pSurf = 1 #atm Mean sea level pressure

# Parameter ranges
range_s0 = (1E2, 1E4) #W m^-2
range_sT = (1E3, 1E5) #K
range_r = (1E5, 1E8) #m
range_M = (1E18, 1E30) #kg
range_fracOcn = (0, 1) #Dimensionless
range_co2 = (0, 1E-3) #ppm atmospheric CO2
range_pSurf = (0.7, 1.3) #atm Surface pressure

# Initial conditions (Earth-like)
# TODO Determine what actually happens for Earth
init_Tatm = 200
init_Tsurf = 250
init_Tocn = 250

init_Qatm = 1E-3 #kg kg^-1 Concentration of atmospheric water vapour
init_Qsurf = 0 # Land moisture TODO Figure out what variety of moisture to use for surface

## Universal Constants
c = 2.99E8 #m s^-1 Speed of light in a vacuum
k_b = 1.381E-23 #J K^-1 Boltzmann constant
h = 6.626E-34 #J Hz^-1 Planck constant
sigma = 5.6704E-8 #Wm^-2 K^-4 Stefan-Boltzman constant
G = 6.674E-11 #m^3 kg^-1 s^-2 Newtonian constant of gravitation
R_d = 287 #J kg^-1 K^-1 Ideal gas constant for dry air NOTE This assumes a vaguely Earth-like atmosphere
# TODO Get R_v for use when applying heat fluxes
paToAtm = 101325 #Pa atm^-1 Conversion factor
alpha_lnd = 0.25 # Very, very rough estimate for bare silicate rock
alpha_ocn = 0.06 # Quite reasonable estimate for open ocean
# TODO Get surface heat capacities of land, ocean for use when applying heat fluxes

## Case setup
def surfGravity(M:float|ArrayLike[float], r:float|ArrayLike[float]) -> float|ArrayLike[float]:
    """
    Get's surface gravity based on planetary mass and the gravitational shell theorem (g = GM/r**2). Used in the hydrostatic equation when determining atmospheric thickness.
    """
    return G * M/r**2

def monteCarloParams(n:int = 1) -> dict[str, float]|ArrayLike[float]:
    """
    Makes n random sets of parameters describing planets, with each variable constrained by the range set above. Some are randomly sampled following a uniform distribution, while others are distributed from a logarithmic distribution to add more meaningful variety.
    """
    def linearSample(range_var):
        diff_var = range_var[1] - range_var[0]
        return rand(n) * diff_var + range_var[0]

    def logSample(range_var):
        logMin_var = np.log(range_var[0])
        logDiff_var = np.log(range_var[1]) - logMin_var
        return np.exp(rand(n) * logDiff_var + logMin_var)

    s0 = logSample(range_s0)
    r = logSample(range_r)
    M = logSample(range_M)
    A = np.pi * r**2
    fracOcn = linearSample(range_fracOcn)
    A_ocn, A_lnd = A * fracOcn, A * (1 - fracOcn)
    co2 = logSample(range_co2)
    pSurf = linearSample(range_pSurf)

    g = surfGravity(M, r)

    if n > 1:
        def hstackPrep(arrIn):
            return np.transpose(np.atleast_2d(arrIn))

        bigOutArr = np.hstack((hstackPrep(s0), hstackPrep(A_ocn), hstackPrep(A_lnd), hstackPrep(g), hstackPrep(co2), hstackPrep(pSurf)))
        return bigOutArr

    return {'s0':s0, 'A_ocn':A_ocn, 'A_lnd':A_lnd, 'g':g, 'co2':co2, 'pSurf':pSurf}

def makeLayers(pSurf:float, nLayers:int=4, pFactor:float=0.75) -> ArrayLike[float]:
    """
    Makes nLayers layers spaced in pressure by a factor of pFactor, which must be in the range (0,1). Returns the thickness and mean pressure of each layer.
    """
    ps = pSurf * np.logspace(0, nLayers, nLayers+1, base=pFactor) #atm Pressure at layer bounds. Sequence is [pSurf, 0.75 * pSurf, 0.75**2 * pSurf, ...]. Goes for nLayers+1 elements

    return ps

## Radiation
def stefanBoltzman(T:float|ArrayLike[float]) -> float|ArrayLike[float]:
    """
    F = sigma * T ** 4
    """
    return sigma * T**4

def layerProperties(pBot:float|ArrayLike[float], pTop:float|ArrayLike[float], T:float|ArrayLike[float], g:float) -> tuple[float|ArrayLike[float], float|ArrayLike[float]]:
    """
    Uses the hydrostatic equation (dP/dz = -rho g) to determine the vertical thickness of atmosphere between two pressure levels. Input should satisfy p2 < p1 so that p2 is higher in the column, otherwise a negative thickness will be provided. Also returns
    """
    pBot_pa, pTop_pa = pBot * paToAtm, pTop * paToAtm #Pa from atm
    pMid = (pBot_pa + pTop_pa) / 2 #Pa
    rhoMid = pMid / (R_d * T) #kg m^-3
    Ls = -rhoMid * g / (pTop_pa - pBot_pa) #m
    return Ls, pMid/paToAtm

def plancksLaw(T:float|ArrayLike[float], wavelength:float|ArrayLike[float]) -> float|ArrayLike[float]:
    """
    Computes Planck's law to give the amount of radiation at a given wavelength. See https://topex.ucsd.edu/rs/radiation.pdf
    """
    B = 2 * h * c**2 / (wavelength**5 * np.exp(h * c/(wavelength * k_b * T) - 1)) #W m^-3 sr^-1 Spectral radiance
    return B

# Set global objects that have more meaningful values assigned by hapiInit()
hapiStarted = False
def getAbsCoeffs(): return None

def hapiInit(nu_min:int|float=100, nu_max:int|float=1E5, nu_step:int=10):
    """
    Fetches relevant data from the HITRAN API (HAPI) and prepares 
    """
    hapi.db_begin(os.path.join('~', 'hitran-api_data'))
    hapi.fetch('H2O',1,1,nu_min,nu_max)
    hapi.fetch('CO2',1,1,nu_min,nu_max)

    global getAbsCoeffs
    getAbsCoeffs = functools.partial(hapi.absorptionCoefficient_Lorentz, WavenumberRange=(nu_min, nu_max), WavenumberStep=nu_step, HITRAN_units=False) # HITRAN_units=False means coefficients will be in cm^-1, as required by hapi.absorptionspectrum

    global hapiStarted
    hapiStarted = True

def netAbs(T_emission:float, T_atm:float, P_atm:float, L:float, co2:float, Q:float) -> tuple[float, float]:
    """
    Calculates the absorption coefficient for a layer of the atmosphere.
    """
    if not hapiStarted:
        hapiInit()

    environment_h2o = {"T": T_atm, "p": P_atm * Q}
    environment_co2 = {"T": T_atm, "p": P_atm * co2}

    # Get absorption coefficients in cm^-1
    nu, absCoeff_h2o = getAbsCoeffs(SourceTables="H2O", Environment=environment_h2o)
    _, absCoeff_co2 = getAbsCoeffs(SourceTables="CO2", Environment=environment_co2)

    # Apply physical absorption coefficients to layer of thickness L
    _, abs_h2o = hapi.absorptionSpectrum(nu, absCoeff_h2o, Environment={'l':L})
    _, abs_co2 = hapi.absorptionSpectrum(nu, absCoeff_co2, Environment={'l':L})

    B_incoming = plancksLaw(T_emission, 1/nu) #W m^-3 sr^-1 Spectral radiance

    A = B_incoming * (abs_h2o + abs_co2) / np.sum(B_incoming) #Dimensionless Normalized absorption amount, will fall in range [0,1]

    return A

def absFromComposition(ps:ArrayLike[float], T_layers:ArrayLike[float], T_emissions:ArrayLike[float], co2:float, Q:float, g:float):
    """
    Gets the absorption coefficient of both short- and longwave radiation for each layer of the atmosphere.
    """
    Ls, pMids = layerProperties(ps[:-1], ps[1:], T_layers, g)

    absorption = np.zeros((2, len(T_layers))) # Rows are long- and shortwave radiation respectively. Collumns are layer.
    for i, T_emission in enumerate(T_emissions):
        for j, (T_atm, P_atm, L) in enumerate(zip(T_layers, pMids, Ls)):
            absorption[i,j] = netAbs(T_emission, T_atm, P_atm, L, co2, Q) #Dimensionless Normalized absorption amount, will fall in range [0,1]

    return absorption

def columnRad_fromEnd(A:ArrayLike[float], F:float) -> tuple[ArrayLike[float],float]:
    """
    Computes radiative fluxes per layer based on their absorbancy fractions and the initial flux hitting the layer represented by element 0 of A. Returns this as an array, and also returns a float representing the outgoing flux after all the layers.
    """
    cumPenetrateDown = np.cumprod(1-A) #Dimensionless Fraction of F that penetrates to layer n

    flux_cumPenetrateDown = cumPenetrateDown * F #W m^-2 Flux penetrating each layer
    flux_cumDown = np.append(flux_cumPenetrateDown[::-1], F)[::-1] #W m^-2 Adds s0 as 0th element, moving the rest down. Now represents fluxes in and out of each layer
    flux_byLayer = flux_cumDown[1:] - flux_cumDown[:-1] #W m^-2 Flux absorbed by each layer

    return flux_byLayer, flux_cumPenetrateDown[-1]

def columnRad_fromAtm(A: ArrayLike[float], i:int, T_i:float) -> tuple[ArrayLike[float],float]:
    """
    Computes the net latent heat flux at each level of the atmosphere caused by the ith layer, which has temperature T_i. Also returns the radiation emitted by layer i that is incident on the surface.
    """
    lw_eachDirection = stefanBoltzman(T_i)

    if i > 0:
        bot, lw_toSurf = columnRad_fromEnd(A[:i], lw_eachDirection)
    else:
        bot = []
        lw_toSurf = lw_eachDirection

    mid = [2 * lw_eachDirection]

    if i < len(A):
        top, _ = columnRad_fromEnd(A[i:], lw_eachDirection)
    else:
        top = []

    lw_byLayer = np.array(bot + mid + top)
    return lw_byLayer, lw_toSurf

def boxModelIter(params:dict, init:dict, outFile:str|None = None, A_all:ArrayLike|None = None) -> tuple[dict,ArrayLike]:
    """
    Iterates forward following the system of differential equations, optionally saving the model state to the provided file path.

    Params will have keys s0, A_ocn, A_lnd, g, co2, and pSurf. init will have keys T_atm (list), T_lnd, T_ocn, Q_atm, and Q_surf
    """
    if A_all is None:
        T_emissions = [params['T_stellar'], init['T_lnd'], init['T_ocn']] + init['T_atm'].tolist()
        A_all = absFromComposition(params['pSurf'], init['T_atm'], T_emissions, params['co2'], init['Q_atm'], params['g']) # Array with 2 rows representing A_SW and A_LW, and columns representing atmosphere slabs

    # Radiative fluxes originating from stellar or surface emissions
    sw_atmDown, sw_surfDown = columnRad_fromEnd(A_all[0], params['s0']) #W m^-2, W m^-2 Absorbed by layer, incident on surface

    sw_lndAbs = (1 - alpha_lnd) * sw_surfDown #W m^-2
    sw_ocnAbs = (1 - alpha_ocn) * sw_surfDown #W m^-2
    sw_lndUp = sw_surfDown - sw_lndAbs #W m^-2
    sw_ocnUp = sw_surfDown - sw_ocnAbs #W m^-2

    sw_atmUpLnd, _ = columnRad_fromEnd(A_all[0,::-1], sw_lndUp) #W m^-2, W m^-2 Absorbed by layer, outgoing at TOA (not needed)
    sw_atmUpOcn, _ = columnRad_fromEnd(A_all[0,::-1], sw_ocnUp) #W m^-2, W m^-2 Absorbed by layer, outgoing at TOA (not needed)

    lw_lndUp = stefanBoltzman(init['T_lnd'])
    lw_ocnUp = stefanBoltzman(init['T_ocn'])

    lw_atmUpLnd, _ = columnRad_fromEnd(A_all[1,::-1], lw_lndUp) #W m^-2, W m^-2 Absorbed by layer, outgoing at TOA (not needed)
    lw_atmUpOcn, _ = columnRad_fromEnd(A_all[2,::-1], lw_ocnUp) #W m^-2, W m^-2 Absorbed by layer, outgoing at TOA (not needed)

    # Readiative fluxes originating from atmospheric emissions
    lw_atmFromAtm = np.zeros(len(init['T_atm']))
    lw_surfFromAtm = 0
    for i, (A_i, T_i) in enumerate(zip(A_all[2:], init['T_atm'])):
        lw_atmFromI, lw_surfFromI = columnRad_fromAtm(A_i, i, T_i)
        lw_atmFromAtm += lw_atmFromI
        lw_surfFromAtm += lw_surfFromI

    # TODO Compute moisture fluxes. General framework:
    # q_ocn = 0.98 * q_sat(T_surf, P_surf)
    # q_lnd = beta * q_sat * q_sat(T_surf, P_surf)
    # Evap = rho_surf * C_E * U * (q_surf - q_atm) #kg m^-2 s^-1. Multiply by area, divide by mass of atmosphere (!!) to get change to q_atm
    # C_E = bulk moisture transfer coefficient. Get value from https://doi.org/10.1029/2022JD037219
    # U = wind speed. Use 6ms^-1 for ocean, 3ms^-1 for land

    # Precip = C * (P_top - P_bot) / g #kg m^-2 s^-1
    # C = max(0, RH - RH_Crit) / tau_p #s^-1
    # Get RH from q, Clausius-Claperyon(T, P)
    # tau_p = 3 * 3600 #s Precipitation conversion timescale, three hours

    # Assume constant specific humidity throughout atmosphere, so that it follows log of pressure/only has one flux to compute

    # Do a latent heat flux between the surface and first layer of the atmosphere to avoid self-discrepancies

    # Misc sources for moisture stuff:
    # ISCA moisture (too complicated for this model, requires rising air): https://execlim.github.io/Isca/modules/lscale_cond.html
    # https://doi.org/10.1175/1520-0493(1989)117%3C0536:ASPOLS%3E2.0.CO;2
    # https://doi.org/10.1029/95JC03205


    # TODO Net energy fluxes (radiative + latent heat)


    outState = deepcopy(init) # To be adjusted by fluxes

    return outState, A_all

def boxModel(n:int, outDir:str):
    """
    Driver for the box model
    """

    # TODO Use monteCarloParams() to set up n cases

    # TODO Use boxModelIter() to iterate forward until equilibrium or some cap of timesteps
