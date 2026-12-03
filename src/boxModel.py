"""
Created: November 2026 by Camden Opfer

A simple box model with one box each for the atmosphere, surface, and land. Parameters are intended to be observable by telescopes, so they include stellar insolation at the TOA of the planet, radius of the exoplanet, and atmospheric composition. While ocean fraction and atmospheric thickness may be hard to measure, they are extremely important to this kind of energy budget model. If applying this model in a exoplanet hunt, it may be worth varying those two variables to see if there's any configuration in which the observable parameters could correspond to a habitable planet.

Assumptions I wish weren't made:
- Fixed, land and ocean albedos
- Ideal gas constant of dry air, which essentially assumes N2 is dominant
"""

import os
from copy import deepcopy
import functools
from warnings import warn
from time import time
import numpy as np
from numpy.typing import ArrayLike
import hapi
from utils import log, createLogger

## Logging Setup
try:
    fileDir = os.path.dirname(__file__)
    logDir = os.path.join(fileDir, '..', 'logs')
except NameError:
    logDir = '..'
logFile = os.path.join(logDir, f'log_{int(time())}.txt')

createLogger(logFile)

## Model Parameters
# Earth-like parameters
earth_s0 = 1361.0/4 #W m^-2 TOA insolation from https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html
earth_sT = 5777. #K Temperature of the Sun
earth_r = 6.371E6 #m Authalic radius of Earth (gives the right surface area), taken from https://link.springer.com/content/pdf/10.1007/s001900050278.pdf
earth_M = 5.972E24 #kg Planetary mass from https://nssdc.gsfc.nasa.gov/planetary/factsheet/earthfact.html
earth_fracOcn = 0.708 #Dimenstionless Fraction of Earth covered in ocean
earth_co2 = 3.9E-4 #kgkg^-1 Atmospheric CO2 concentration (ish)
earth_P_surf = 101325 #Pa Mean sea level pressure

# Venus parameters
venus_s0 = 2601.3/4 #W m^-2 TOA insolation from https://nssdc.gsfc.nasa.gov/planetary/factsheet/venusfact.html
venus_sT = 5777. #K Temperature of the Sun
venus_r = 6.051E6 #m Authalic radius of Venus (gives the right surface area)
venus_M = 4.8673E24 #kg Planetary mass from https://nssdc.gsfc.nasa.gov/planetary/factsheet/venusfact.html
venus_fracOcn = 0 #Dimenstionless Fraction of Venus covered in ocean
venus_co2 = 0.9974 #kgkg^-1 Atmospheric CO2 concentration from https://doi.org/10.1088%2F0034-4885%2F66%2F10%2FR04 converted from mol% to kg kg^-1 by molar mass of CO2, using the rest of the atmosphere being Nitrogen
venus_P_surf = 9.3e6 #Pa Mean sea level pressure, given as 96 bar in https://doi.org/10.1088%2F0034-4885%2F66%2F10%2FR04

# Mars parameters
mars_s0 = 2601.3/4 #W m^-2
mars_sT = 5777. #K Temperature of the Sun
mars_r = 3.389E6 #m Authalic radius of Mars (gives the right surface area)
mars_M = 6.4169E23 #kg Mass of Mars, taken from https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html
mars_fracOcn = 0.3 #Dimenstionless For fun, have a bit of ocean (melted ice caps or something)
mars_co2 = 0.959 #kgkg^-1 Atmospheric CO2 concentration from https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html converted from mol% to kg kg^-1 by molar mass of CO2, using the rest of the major components to determine overall molar volume
mars_P_surf = 636 #Pa Mean sea level pressure, given 6.36mb by https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html

# Parameter ranges
range_s0 = (1E2, 1E4) #W m^-2
range_sT = (1E3, 1E5) #K
range_r = (1E5, 1E8) #m
range_M = (1E18, 1E30) #kg
range_fracOcn = (0, 1) #Dimensionless
range_co2 = (0, 1E-3) #ppm atmospheric CO2
range_pSurf = (7E4, 1.3E5) #Pa Surface pressure

# Initial conditions (vaguely Earth-like)
init_Tatm = np.array([285., 230., 200., 180.])
init_Tlnd = 285.
init_Tocn = 285.
init_Qsurf = 8.E-3 #kg kg^-1 Surface specific humidity
init = {'T_lnd':init_Tlnd, 'T_ocn':init_Tocn, 'T_atm':init_Tatm, 'Q_surf':init_Qsurf}

## Universal Constants
c = 2.99E8 #m s^-1 Speed of light in a vacuum
k_b = 1.381E-23 #J K^-1 Boltzmann constant
h = 6.626E-34 #J Hz^-1 Planck constant
sigma = 5.6704E-8 #Wm^-2 K^-4 Stefan-Boltzman constant
G = 6.674E-11 #m^3 kg^-1 s^-2 Newtonian constant of gravitation
_R_d = 287 #J kg^-1 K^-1 Dry air gas constant for dry air NOTE This assumes a vaguely Earth-like atmosphere
_R_v = 461 #J kg^-1 K^-1 Water vapor gas constant
_epsilon = _R_d / _R_v #Dimensionless Used to convert between dry and wet pressures
_L_v = 2.50E6 #J kg^-1
paToAtm = 1/101325 #atm Pa^-1 Conversion factor
alpha_lnd = 0.25 #Dimensionless Very, very rough estimate of albedo for bare silicate rock
alpha_ocn = 0.06 #Dimensionless Open ocean albedo
_Cp_d = 1004 #J kg^-1 K^-1 Specific heat capacity of dry air
_Cp_v = 1840 #J kg^-1 K^-1 Specific heat capacity of water
Cp_lnd = 1E6 #J m^-2 K^-1 Specific heat of land NOTE This could vary quite a bit, but is accurate for a dry, rocky surface
Cp_ocn = 3E8 #J m^-2 K^-1Specific heat of ocean
_C_H = 1.5E-3 #Dimensionless Bulk transfer coefficient of heat. Arguably a bit high for ocean, and this value varies over land in reality
beta_ocn = 0.98 #Dimensionless The ratio C_E/C_H for ocean, close to 1 since the ocean is saturated
beta_lnd = 0.001 #Dimensionless The ratio C_E/C_H for land, close to 0 since there's no vegetation/soil to trap moisture
_lambda_p = 3 #Dimensionless Constant defining the power decay of specific humidity with pressure
_u_ref = 5 #m s^-1 Wind speed at reference height for use in turbulent flux calculations

moistFluxCoeff = 1E-3 # Slows down moisture fluxes to keep the model stable

## Radiation
def stefanBoltzman(T:float|ArrayLike) -> float|ArrayLike:
    """
    F = sigma * T ** 4
    """
    return sigma * T**4

def layerProperties(P_bot:float|ArrayLike, P_top:float|ArrayLike, T:float|ArrayLike, g:float) -> tuple[float|ArrayLike, float|ArrayLike]:
    """
    Uses the hydrostatic equation (dP/dz = -rho g) to determine the vertical thickness of atmosphere between two pressure levels. Input should satisfy p2 < p1 so that p2 is higher in the column, otherwise a negative thickness will be provided. Also returns pressure at the middle of the column.
    """
    pMid = (P_bot + P_top) / 2 #Pa
    rhoMid = pMid / (_R_d * T) #kg m^-3
    Ls = -(P_top - P_bot) / rhoMid * g #m
    return Ls, pMid

def layerQ(Q_surf:float, P_atm:ArrayLike, lambda_p:float = _lambda_p) -> ArrayLike:
    """
    Follows equation 8b of https://doi.org/10.1175/1520-0450(2000)039%3C1059:EMPUAM%3E2.0.CO;2 to give a column of specific humidity values (kg kg^-1) from the surface humidity and column pressure values.
    """
    return Q_surf * (P_atm / P_atm[0])**lambda_p

def plancksLaw(T:float|ArrayLike, wavelength:float|ArrayLike) -> float|ArrayLike:
    """
    Computes Planck's law to give the amount of radiation at a given wavelength. See https://topex.ucsd.edu/rs/radiation.pdf
    """
    B = 2 * h * c**2 / (wavelength**5 * np.exp(h * c/(wavelength * k_b * T) - 1)) #W m^-3 sr^-1 Spectral radiance
    return B

# Set global objects that have more meaningful values assigned by hapiInit()
hapiStarted = False
def getAbsCoeffs(): return None

def hapiInit(nu_min:int|float=100, nu_max:int|float=1E5, nu_step:float=0.01):
    """
    Fetches relevant data from the HITRAN API (HAPI) and prepares a function for retrieving particular values stored in 
    """
    hitranRoot = os.path.join(os.path.expanduser('~'), 'hitran-api_data')
    if not os.path.exists(hitranRoot):
        hapi.db_begin(hitranRoot)
        hapi.fetch('H2O',1,1,nu_min,nu_max)
        hapi.fetch('CO2',2,1,nu_min,nu_max)
    else:
        hapi.db_begin(hitranRoot)

    global getAbsCoeffs
    getAbsCoeffs = functools.partial(hapi.absorptionCoefficient_Voigt, WavenumberRange=(nu_min, nu_max), WavenumberStep=nu_step, HITRAN_units=False) # HITRAN_units=False means coefficients will be in cm^-1, as required by hapi.absorptionspectrum

    global hapiStarted
    hapiStarted = True

def netAbs(T_emissions:float, T_atm:float, P_atm:float, L:float, co2:float, Q:float) -> tuple[float, float]:
    """
    Calculates the absorption coefficient for a layer of the atmosphere. Uses Lorentz absorption coefficients in Beer's Law (I = I_0 * e**(-mu * d)), following section 4.4 of the Hitran documentation (https://hitran.org/static/hapi/hapi_manual.pdf)
    """
    if not hapiStarted:
        hapiInit()

    P_atm *= paToAtm

    if T_atm < 0 or T_atm > 5000:
        raise ValueError(f'Hitran API (HAPI) requires environmental temperatures between 0K and 5000K, but was provided temperature of {T_atm:.2e}K.')

    environment = {"T": T_atm, "p": P_atm}

    components_h2o = ((1, 1, Q),)
    components_co2 = ((2, 1, co2),)
    diluent = {"air": 1.0} # NOTE Assumes Earth-like atmosphere! But at least the H2O and CO2 concentrations can be totally different

    # Get absorption coefficients in cm^-1
    nu, absCoeff_h2o = getAbsCoeffs(Components=components_h2o, SourceTables="H2O", Environment=environment, Diluent=diluent)
    _, absCoeff_co2 = getAbsCoeffs(Components=components_co2, SourceTables="CO2", Environment=environment, Diluent=diluent)

    # Apply physical absorption coefficients to layer of thickness L*100 (convert from m to cm)
    _, abs_h2o = hapi.absorptionSpectrum(nu, absCoeff_h2o, Environment={'l':L*100})
    _, abs_co2 = hapi.absorptionSpectrum(nu, absCoeff_co2, Environment={'l':L*100})

    wavelengths = 1 / (nu * 100) #m Wavelength taken from wavenumbers given by Hitran in cm^-1
    Abs = np.zeros((len(T_emissions)), dtype=float)
    for i, T_emission in enumerate(T_emissions):
        B_incoming = plancksLaw(T_emission, wavelengths) #W m^-3 sr^-1 Spectral radiance

        Abs[i] = np.sum(B_incoming * (abs_h2o + abs_co2)) / np.sum(B_incoming) #Dimensionless Normalized absorption amount, will fall in range [0,1]

    return Abs

def absFromComposition(P_layers:ArrayLike, T_layers:ArrayLike, T_emissions:ArrayLike, co2:float, Q_layers:float, g:float):
    """
    Gets the absorption coefficient of both short- and longwave radiation for each layer of the atmosphere.
    """
    Ls, pMids = layerProperties(P_layers[:-1], P_layers[1:], T_layers, g)

    Abs = np.zeros((len(T_emissions), len(T_layers))) # Rows are long- and shortwave radiation respectively. Columns are layer.
    for i, (T_layer, P_layer, L, Q_layer) in enumerate(zip(T_layers, pMids, Ls, Q_layers)):
        Abs[:,i] = netAbs(T_emissions, T_layer, P_layer, L, co2, Q_layer) #Dimensionless Normalized absorption amount, will fall in range [0,1]

    return Abs

def columnRad_fromEnd(Abs:ArrayLike, F:float, downwelling:bool = False) -> tuple[ArrayLike,float]:
    """
    Computes radiative fluxes per layer based on their absorbancy fractions and the initial flux hitting the layer represented by element 0 of A. Returns this as an array, and also returns a float representing the outgoing flux after all the layers.
    """
    if downwelling:
        Abs = Abs[::-1]

    cumPenetrateDown = np.cumprod(1-Abs) #Dimensionless Fraction of F that penetrates to layer n

    flux_cumPenetrateDown = cumPenetrateDown * F #W m^-2 Flux penetrating each layer
    flux_cumDown = np.append(flux_cumPenetrateDown[::-1], F)[::-1] #W m^-2 Adds s0 as 0th element, moving the rest down. Now represents fluxes in and out of each layer
    flux_byLayer = flux_cumDown[:-1] - flux_cumDown[1:] #W m^-2 Flux absorbed by each layer

    if downwelling:
        flux_byLayer = flux_byLayer[::-1]

    return flux_byLayer, flux_cumPenetrateDown[-1]

def columnRad_fromAtm(Abs:ArrayLike, i:int, T_i:float) -> tuple[ArrayLike,float]:
    """
    Computes the net latent heat flux at each level of the atmosphere caused by the ith layer, which has temperature T_i. Also returns the radiation emitted by layer i that is incident on the surface. Since the surface is assumed to be a perfect emitter of longwave(-ish) radiation, Kirchoff's Law says it will also fully absorb this flux, simplifying things considerably.
    """
    lw_eachDirection = stefanBoltzman(T_i) * Abs[i] # Apply Kirchoff's law here so that emissivity != 1

    if i > 0:
        bot, lw_toSurf = columnRad_fromEnd(Abs[:i], lw_eachDirection, downwelling=True)
        bot = bot.tolist()
    else:
        bot = []
        lw_toSurf = lw_eachDirection

    mid = [-2 * lw_eachDirection]

    if i+1 < len(Abs):
        top, _ = columnRad_fromEnd(Abs[i+1:], lw_eachDirection)
        top = top.tolist()
    else:
        top = []

    lw_byLayer = np.array(bot + mid + top)
    return lw_byLayer, lw_toSurf


## Turbulence & Moisture
# Turbulent fluxes are largely taken from https://doi.org/10.1175/1520-0469(1992)049%3C2183:SOTBTC%3E2.0.CO;2
# Does not assume life actually exists, so evaporation over land is very tiny with the idea that runoff is near-instant. This leads to a big P-E discrepancy between ocean and land, and a resultant difference of latent heat flux.
def clausiusClapeyron(T:float|ArrayLike, L:float = _L_v, R_v:float = _R_v, e_0:float = 611.3, T_0:float = 273.15) -> float|ArrayLike:
    """
    Computes the Clausius Claperyon equation e = e_0 * exp(L/R_V * (1/T_0 - 1/T)) to find (saturation) vapour pressure based on (dew point) temperature in Kelven (T) and physical constants L, T_0, and R_v. Output units are Pa.
    """
    return e_0 * np.exp(L / R_v * (1 / T_0 - 1 / T))

def satVapourPressure(T:float|ArrayLike, P:float, epsilon:float = _epsilon) -> float|ArrayLike:
    """
    Use the Clausius-Claperyon relation and converts the output to specific humidity.
    """
    e_s = clausiusClapeyron(T) #kg kg^-1
    return epsilon * e_s/(P - e_s)

def moistHeatCapacity(Q:float|ArrayLike, Cp_d:float = _Cp_d, Cp_v:float = _Cp_v) -> float|ArrayLike:
    """
    Finds the moist heat capacity of air by applying the heat capacities of dry atmosphere and water proprtionately to their respective concentrations. Output matches units of the input Cp_d and Cp_v (usually J kg^-1 K^-1).
    """
    return (1 - Q) * Cp_d + Q * Cp_v

def moistGasConstant(Q:float|ArrayLike, R_d:float = _R_d, R_v:float = _R_v) -> float|ArrayLike:
    """
    Finds the moist heat capacity of air by applying the heat capacities of dry atmosphere and water proprtionately to their respective concentrations. Output matches units of the input Cp_d and Cp_v (usually J kg^-1 K^-1).
    """
    return (1 - Q) * R_d + Q * R_v

def idealGasLaw(P:ArrayLike|float|None = None, rho:ArrayLike|float|None = None, T:ArrayLike|float|None = None, Q:ArrayLike|float|None = None, R_d:float = _R_d, R_v:float = _R_v) -> ArrayLike|float:
    """
    Applies the ideal gas law, P = rho R_moist T, to find the missing variable.
    """
    if (P is None) + (rho is None) + (T is None) + (Q is None) != 1:
        raise ValueError('Incorrect number of arguments provided to idealGasLaw(). Must have exactly one variable that is "None" to be solved for.')

    if Q is None:
        R = P / (rho * T)
        return (R - R_d) / (R_v - R_d)

    R = moistGasConstant(Q, R_d, R_v)

    if P is None:
        return rho * R * T

    if rho is None:
        return P / (R * T)

    return P / (R * rho)

def sensibleHeat(T_surf:float, T_ref:float, u_ref:float, rho:float, Cp:float, C_H:float = _C_H) -> float:
    """
    Crudely estimates sensible heat flux with bulk properties (temperature and wind) and transfer coefficient (C_H). Output units are W m^-2.
    """
    return Cp * rho * C_H * u_ref * (T_surf - T_ref)

def evaporation(T_surf:float, P_surf:float, Q_surf:float, u_ref:float, rho:float, Cp:float, lnd:bool = True) -> float:
    """
    Crudely estimates latent flux with bulk properties (temperature and wind) and transfer coefficient (C_H). Output units are kg m^-2 s^-1. Can be converted to latent *heat* flux by multiplying by L_v.
    """
    if lnd:
        beta = beta_lnd #Dimensionless
    else:
        beta = beta_ocn #Dimensionless
    C_E = _C_H * beta #Dimensionless

    q_sat = satVapourPressure(T_surf, P_surf) #kg kg^-1

    E = Cp * rho * C_E * u_ref * (q_sat - Q_surf)

    return max(0, E) * moistFluxCoeff

def precipitation(T_atm:ArrayLike, Q_surf:float, P_atm:ArrayLike, g:float, r_c:float=0.7, tau_c:float = 43200, lambda_p:float = _lambda_p) -> float:
    """
    Computes precipitation rate in kg m^-2s^-1. Uses the Betts-Miller parameterization, which is the ISCA precipitation scheme (https://execlim.github.io/Isca/modules/convection_simple_betts_miller.html, https://doi.org/10.1175/JAS3935.1)
    """
    # W = 1/g * np.trapezoid(Q_atm, P_atm) #kg m^-2
    W = Q_surf * P_atm[0] / (g * (lambda_p + 1)) #kg m^-2 With the simple, power-law distribution of water vapour, the integral can be solved analytically

    Q_star = satVapourPressure(T_atm, P_atm) #kg kg^-1
    q_star = Q_star / (1 + Q_star) #kg kg^-1

    W_star = 1/g * np.trapezoid(q_star, P_atm) #kg m^-2

    P = (W - r_c * W_star) / tau_c #kg m^-2 s^-1

    return max(0, P) * moistFluxCoeff

## Case setup
def surfGravity(M:float|ArrayLike, r:float|ArrayLike) -> float|ArrayLike:
    """
    Get's surface gravity based on planetary mass and the gravitational shell theorem (g = GM/r**2). Used in the hydrostatic equation when determining atmospheric thickness. Output is in m s^-2.
    """
    return G * M/r**2

def monteCarloParams(n:int = 1) -> dict[str, float]|list[dict[str, float]]:
    """
    Makes n random sets of parameters describing planets, with each variable constrained by the range set above. Some are randomly sampled following a uniform distribution, while others are distributed from a logarithmic distribution to add more meaningful variety.
    """
    rng = np.random.default_rng()

    def linearSample(range_var):
        diff_var = range_var[1] - range_var[0]
        return rng.random(n) * diff_var + range_var[0]

    def logSample(range_var):
        logMin_var = np.log(range_var[0])
        logDiff_var = np.log(range_var[1]) - logMin_var
        return np.exp(rng.random(n) * logDiff_var + logMin_var)

    s0s = logSample(range_s0)
    sTs = linearSample(range_sT)
    rs = logSample(range_r)
    Ms = logSample(range_M)
    fracOcns = linearSample(range_fracOcn)
    co2s = logSample(range_co2)
    P_surfs = linearSample(range_pSurf)

    A_surf = np.pi * rs**2
    A_ocns, A_lnds = A_surf * fracOcns, A_surf * (1 - fracOcns)
    gs = surfGravity(Ms, rs)

    params = [{'s0':s0s[0], 'T_stellar':sTs[0], 'A_ocn':A_ocns[0], 'A_lnd':A_lnds[0], 'g':gs[0], 'co2':co2s[0], 'P_surf':P_surfs[0]}] * n # Allocate memory for list with n param dicts

    if n == 1:
        return params

    for i, (s0, sT, A_ocn, A_lnd, g, co2, P_surf) in enumerate(zip(s0s[1:], sTs[1:], A_ocns[1:], A_lnds[1:], gs[1:], co2s[1:], P_surfs[1:])):
        params[i] = {'s0':s0, 'T_stellar':sT, 'A_ocn':A_ocn, 'A_lnd':A_lnd, 'g':g, 'co2':co2, 'P_surf':P_surf}

    return params

def makeLayers(P_surf:float, nLayers:int=4, pFactor:float=0.75) -> ArrayLike:
    """
    Makes nLayers layers spaced in pressure by a factor of pFactor, which must be in the range (0,1). Returns the thickness and mean pressure of each layer.
    """
    P_atm = P_surf * np.logspace(0, nLayers, nLayers+1, base=pFactor) #atm Pressure at layer bounds. Sequence is [P_surf, 0.75 * P_surf, 0.75**2 * P_surf, ...]. Goes for nLayers+1 elements

    return P_atm


## Box Model
def boxModelIter(params:dict, inState:dict, Abs_all:ArrayLike|None = None, timestep:float = 43200) -> tuple[dict,ArrayLike]:
    """
    Iterates forward following the system of differential equations/fluxes defining the box model, applying the radiative, moisture, and turbulent flux calculation methods defined above.
    """
    ## Compute fluxes
    P_atm = makeLayers(params['P_surf'])
    Q_atm = layerQ(inState['Q_surf'], P_atm)

    if Abs_all is None:
        T_emissions = [params['T_stellar'], inState['T_lnd'], inState['T_ocn']] + inState['T_atm'].tolist()
        Abs_all = absFromComposition(P_atm, inState['T_atm'], T_emissions, params['co2'], Q_atm, params['g']) # Array with 2 rows representing Abs_SW and Abs_LW, and columns representing atmosphere slabs

    # Radiative fluxes originating from stellar or surface emissions
    sw_atmDown, sw_surfDown = columnRad_fromEnd(Abs_all[0], params['s0'], downwelling=True) #W m^-2, W m^-2 Absorbed by layer, incident on surface
    # log(f'sw_atmDown, sw_surfDown = {sw_atmDown}, {sw_surfDown:.2e}')

    sw_lndIn = (1 - alpha_lnd) * sw_surfDown #W m^-2
    sw_ocnIn = (1 - alpha_ocn) * sw_surfDown #W m^-2
    sw_lndUp = sw_surfDown - sw_lndIn #W m^-2
    sw_ocnUp = sw_surfDown - sw_ocnIn #W m^-2

    sw_atmUpLnd, _ = columnRad_fromEnd(Abs_all[0], sw_lndUp) #W m^-2, W m^-2 Absorbed by layer, outgoing at TOA (not needed)
    sw_atmUpOcn, _ = columnRad_fromEnd(Abs_all[0], sw_ocnUp) #W m^-2, W m^-2 Absorbed by layer, outgoing at TOA (not needed)

    # log(f'sw_atmUpLnd = {sw_atmUpLnd}')
    # log(f'sw_atmUpOcn = {sw_atmUpOcn}')

    lw_lndUp = stefanBoltzman(inState['T_lnd'])
    lw_ocnUp = stefanBoltzman(inState['T_ocn'])

    lw_atmUpLnd, _ = columnRad_fromEnd(Abs_all[1], lw_lndUp) #W m^-2, W m^-2 Absorbed by layer, outgoing at TOA (not needed)
    lw_atmUpOcn, _ = columnRad_fromEnd(Abs_all[2], lw_ocnUp) #W m^-2, W m^-2 Absorbed by layer, outgoing at TOA (not needed)

    # log(f'lw_atmUpLnd = {lw_atmUpLnd}')
    # log(f'lw_atmUpOcn = {lw_atmUpOcn}')

    # Readiative fluxes originating from atmospheric emissions
    lw_atmFromAtm = np.zeros(len(inState['T_atm'])) #W m^-2 To be filled with net flux from intra-atmospheric longwave emissions
    lw_surfFromAtm = 0 #W m^-2 To be filled with net downward longwave flux from the atmosphere
    for i, (Abs_i, T_i) in enumerate(zip(Abs_all[2:], inState['T_atm'])):
        lw_atmFromI, lw_surfFromI = columnRad_fromAtm(Abs_i, i, T_i)
        # log(f'lw_atmFromI, lw_surfFromI = {lw_atmFromI}, {lw_surfFromI}')
        lw_atmFromAtm += lw_atmFromI
        lw_surfFromAtm += lw_surfFromI

    # Moisture and turbulent heat fluxes
    rho_surf = idealGasLaw(params['P_surf'], T = inState['T_atm'][0], Q = inState['Q_surf']) #kg m^-3 Density of the surface layer, used as rho_ref for turbulent fluxes
    Cp = moistHeatCapacity(inState['Q_surf']) #J kg^-1 K^-1
    evap_lnd = evaporation(inState['T_lnd'], params['P_surf'], inState['Q_surf'], _u_ref, rho_surf, Cp) #kg m^-2 s^-1 Evaporative moisture flux over land
    evap_ocn = evaporation(inState['T_ocn'], params['P_surf'], inState['Q_surf'], _u_ref, rho_surf, Cp, lnd=False) #kg m^-2 s^-1 Evaporative moisture flux over ocean
    precip = precipitation(inState['T_atm'], inState['Q_surf'], P_atm[:-1], params['g']) #kg m^-2 s^-1 Precipitation flux over land

    moistureFlux_lnd = evap_lnd - precip #kg m^-2 s^-1 Net flux of moisture into the atmosphere over land
    moistureFlux_ocn = evap_ocn - precip #kg m^-2 s^-1 Net flux of moisture into the atmosphere over ocean

    QL_lnd = evap_lnd * _L_v #W m^-2 Latent heat flux into the atmosphere over land. Precipitation all runs, off, so this is only evaporation-based. Will be tiny, but needed for closure
    QL_ocn = evap_ocn * _L_v #W m^-2 Latent heat flux into the atmosphere over ocean. Likely a significant flux since evaporation is supplied by infinite water

    QH_lnd = sensibleHeat(inState['T_lnd'], inState['T_atm'][0], _u_ref, rho_surf, Cp) #W m^-2 Sensible heat flux into the atmosphere over land
    QH_ocn = sensibleHeat(inState['T_ocn'], inState['T_atm'][0], _u_ref, rho_surf, Cp) #W m^-2 Sensible heat flux into the atmosphere over ocean

    ## Apply fluxes to model state
    outState = deepcopy(inState) # To be adjusted by fluxes

    # Scaling factors for fluxes
    A_tot = params['A_lnd'] + params['A_ocn'] #m^2 Total planetary surface area
    Cp_atm = moistHeatCapacity(Q_atm[:-1])
    m_atm = (P_atm[:-1] - P_atm[1:]) * A_tot / params['g'] #kg Mass of each atmospheric layer

    # Surface fluxes
    netHeat_lnd = sw_lndIn + lw_surfFromAtm + QH_lnd + QL_lnd - lw_lndUp #W m^-2 Net heat flux into land
    deltaT_lnd = netHeat_lnd / Cp_lnd * timestep #K Change in temperature at end of timestep due to net heat fluxes

    netHeat_ocn = sw_ocnIn + lw_surfFromAtm + QH_ocn + QL_ocn - lw_ocnUp #W m^-2 Net heat flux into land
    deltaT_ocn = netHeat_ocn / Cp_ocn * timestep #K Change in temperature at end of timestep due to net heat fluxes

    sw_atmUp = (sw_atmUpLnd * params['A_lnd'] + sw_atmUpOcn * params['A_ocn']) / A_tot #W m^-2 Weighted average heat flux from upwelling (reflected) shortwave radiation
    lw_atmUp = (lw_atmUpLnd * params['A_lnd'] + lw_atmUpOcn * params['A_ocn']) / A_tot #W m^-2 Weighted average heat flux from upwelling (terrestrially emitted) longwave radiation
    netHeat_atm = sw_atmDown + sw_atmUp + lw_atmUp + lw_atmFromAtm #W m^-2 Net radiative heat flux into each layer of the atmopsheric column

    QH_atm = -(QH_lnd * params['A_lnd'] + QH_ocn * params['A_ocn']) / A_tot #W m^-2 Weighted average sensible heat flux
    QL_atm = -(QL_lnd * params['A_lnd'] + QL_ocn * params['A_ocn']) / A_tot #W m^-2 Weighted average latent heat flux
    netHeat_atm[0] += QH_atm + QL_atm #W m^-2 Now, netHeat_atm includes all heat fluxes into each layer of the atmosphere

    deltaT_atm = netHeat_atm * A_tot * timestep / (Cp_atm * m_atm) #K (Js^-1m^-2 m^2 s / Jkg^-1K^-1 kg) Change in temperature for each layer of the atmosphere due to net heat fluxes

    deltaW = (moistureFlux_lnd * params['A_lnd'] + moistureFlux_ocn * params['A_ocn']) / A_tot #kg m^-2 s^-1 Net flux of moisture into the atmosphere
    deltaQ_surf = deltaW * timestep * params['g'] * (_lambda_p + 1) / params['P_surf'] #kg kg^-1 (kgm^-2s^-1 s ms^-2 / kgm^-1s^-2) Change in surface specific humidity based on net flux (P - E). This step comes from solving for Q_surf in W = Q_surf * P_surf / (g * (lambda_p + 1))
    deltaQ_surf = max(-inState['Q_surf'], deltaQ_surf) # Avoid removing more moisture than there is

    # Log individual fluxes for debugging (mostly useful for figuring out stability)
    log(f'netHeat_lnd ({netHeat_lnd:.2e}) = sw_lndIn ({sw_lndIn:.2e}) + lw_surfFromAtm ({lw_surfFromAtm:.2e}) + QH_lnd ({QH_lnd:.2e}) + QL_lnd ({QL_lnd:.2e}) - lw_lndUp ({lw_lndUp:.2e})', 'debug')
    log(f'netHeat_ocn ({netHeat_ocn:.2e}) = sw_ocnIn ({sw_ocnIn:.2e}) + lw_surfFromAtm ({lw_surfFromAtm:.2e}) + QH_ocn ({QH_ocn:.2e}) + QL_ocn ({QL_ocn:.2e}) - lw_ocnUp ({lw_ocnUp:.2e})', 'debug')
    log(f'netHeat_atm[0] ({netHeat_atm[0]:.2e}) = sw_atmDown ({sw_atmDown[0]:.2e}) + sw_atmUp ({sw_atmUp[0]:.2e}) + lw_atmUp ({lw_atmUp[0]:.2e}) + lw_atmFromAtm ({lw_atmFromAtm[0]:.2e}) + QH_atm ({QH_atm:.2e}) + QL_atm ({QL_atm:.2e})', 'debug')
    log(f"deltaQ_surf ({deltaQ_surf:.2e}) = deltaW ({deltaW:.2e}) * timestep ({timestep:.2e}) * params['g'] ({params['g']:.2e}) * (_lambda_p ({_lambda_p:.2e}) + 1) / params['P_surf'] ({params['P_surf']:.2e})", 'debug')

    # Apply fluxes
    outState['T_lnd'] += deltaT_lnd
    outState['T_ocn'] += deltaT_ocn
    outState['T_atm'] += deltaT_atm
    outState['Q_surf'] += deltaQ_surf

    log(f'deltaT_lnd = {deltaT_lnd}', 'debug')
    log(f'deltaT_ocn = {deltaT_ocn}', 'debug')
    log(f'deltaT_atm = {deltaT_atm}', 'debug')
    log(f'deltaQ_surf = {deltaQ_surf}', 'debug')

    return outState, Abs_all

def writeParams(params:dict, outDir:str, paramNum:int):
    """
    Writes a basic text file with the value for each metaparameter in the params dict.
    """
    outFile = os.path.join(outDir, f'params{paramNum}.txt')
    with open(outFile, 'w', encoding='UTF-8') as f:
        for key, val in params.items():
            f.write(f'{key}: {val}\n')

def writeState(states:list[dict], outDir:str, paramNum:int):
    """
    Writes files for each variable in the model state.
    """
    stateArr = np.zeros((len(states), 3 + len(states[0]['T_atm'])), dtype=float)

    for i, state in enumerate(states):
        stateArr[i, 0] = state['T_lnd']
        stateArr[i, 1] = state['T_ocn']
        stateArr[i, 2] = state['Q_surf']
        stateArr[i, 3:] = state['T_atm']

    stateFile = os.path.join(outDir, f'state{paramNum}_{len(states)}.dat')
    log(f'Writing state array to {stateFile}', 'debug')
    np.savetxt(stateFile, stateArr)

def boxModel(outDir:str, n:int = 1, maxIters:int = 200, equilibriumThresh:float = 1, freqA:int = 10, paramsets:list[dict[str, float]]|None = None, timestep:int|float = 43200):
    """
    Driver for the box model. Runs on n metaparameter sets, writing results to outDir. Currently computes absorption for every timestep, but boxModelIter() is setup so it wouldn't be hard for that to be done every m timesteps.
    """
    os.makedirs(outDir, exist_ok = True)

    if paramsets is None:
        paramsets = monteCarloParams(n)

    for i, paramset in enumerate(paramsets):
        log(f'Creating timeseries with paramset {paramset}', 'debug')
        writeParams(paramset, outDir, i)

        state = [deepcopy(init)] * (maxIters + 1)
        needsMoreTime = True
        j = 0
        Abs = None

        while j < maxIters and needsMoreTime:
            log(f'Working on iteration {j}...')
            try:
                newState, Abs = boxModelIter(paramset, state[j], Abs, timestep)
            except (ArithmeticError, ValueError) as e:
                warn('Model diverged.', RuntimeWarning, source=e)
                needsMoreTime = False
            else:
                # Exception not triggered, so prepare for next timestep
                state[j+1] = newState

                dTlnd = state[j+1]['T_lnd'] - state[j]['T_lnd']
                log(f'dTlnd({j}) = {dTlnd:.3f}')
                needsMoreTime = abs(dTlnd) > equilibriumThresh

                j += 1
                if j % freqA == 0:
                    Abs = None

        if j < maxIters: # Reached equilibrium before hitting maxIters
            state = state[:j] # Subset to filled data

        writeState(state, outDir, i)

if __name__ == '__main__':
    earth_A_surf = np.pi * earth_r**2
    earth_A_ocn, earth_A_lnd = earth_A_surf * earth_fracOcn, earth_A_surf * (1 - earth_fracOcn)
    earth_g = surfGravity(earth_M, earth_r)
    earthParams = {'s0':earth_s0, 'T_stellar':earth_sT, 'A_ocn':earth_A_ocn, 'A_lnd':earth_A_lnd, 'g':earth_g, 'co2':earth_co2, 'P_surf':earth_P_surf}

    mars_A_surf = np.pi * mars_r**2
    mars_A_ocn, mars_A_lnd = mars_A_surf * mars_fracOcn, mars_A_surf * (1 - mars_fracOcn)
    mars_g = surfGravity(mars_M, mars_r)
    marsParams = {'s0':mars_s0, 'T_stellar':mars_sT, 'A_ocn':mars_A_ocn, 'A_lnd':mars_A_lnd, 'g':mars_g, 'co2':mars_co2, 'P_surf':mars_P_surf}

    venus_A_surf = np.pi * venus_r**2
    venus_A_ocn, venus_A_lnd = venus_A_surf * venus_fracOcn, venus_A_surf * (1 - venus_fracOcn)
    venus_g = surfGravity(venus_M, venus_r)
    venusParams = {'s0':venus_s0, 'T_stellar':venus_sT, 'A_ocn':venus_A_ocn, 'A_lnd':venus_A_lnd, 'g':venus_g, 'co2':venus_co2, 'P_surf':venus_P_surf}

    # boxModel('../cases/earthStability_20steps', maxIters=2, paramsets=[earthParams])

    boxModel('../cases/solarSystem', maxIters=200, timestep= 3600, paramsets=[earthParams, marsParams, venusParams], equilibriumThresh = 1E-4)
