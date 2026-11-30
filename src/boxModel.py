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
earth_pSurf = 101325 #Pa Mean sea level pressure

# Parameter ranges
range_s0 = (1E2, 1E4) #W m^-2
range_sT = (1E3, 1E5) #K
range_r = (1E5, 1E8) #m
range_M = (1E18, 1E30) #kg
range_fracOcn = (0, 1) #Dimensionless
range_co2 = (0, 1E-3) #ppm atmospheric CO2
range_pSurf = (7E4, 1.3E5) #Pa Surface pressure

# Initial conditions (Earth-like)
# TODO Determine what actually happens for Earth
init_Tatm = 200
init_Tsurf = 250
init_Tocn = 250

init_Qsurf = 1E-3 #kg kg^-1 Specific humidity

## Universal Constants
c = 2.99E8 #m s^-1 Speed of light in a vacuum
k_b = 1.381E-23 #J K^-1 Boltzmann constant
h = 6.626E-34 #J Hz^-1 Planck constant
sigma = 5.6704E-8 #Wm^-2 K^-4 Stefan-Boltzman constant
G = 6.674E-11 #m^3 kg^-1 s^-2 Newtonian constant of gravitation
_R_d = 287 #J kg^-1 K^-1 Dry air gas constant for dry air NOTE This assumes a vaguely Earth-like atmosphere
_R_v = 461 #J kg^-1 K^-1 Water vapor gas constant
_epsilon = _R_d / _R_v #Dimensionless Used to convert between dry and wet pressures
_L_v = 2.50 * 10**6 #J kg^-1
paToAtm = 1/101325 #atm Pa^-1 Conversion factor
alpha_lnd = 0.25 #Dimensionless Very, very rough estimate of albedo for bare silicate rock
alpha_ocn = 0.06 #Dimensionless Open ocean albedo
_Cp_d = 1004 #J kg^-1 K^-1 Specific heat capacity of dry air
_Cp_v = 1840 #J kg^-1 K^-1 Specific heat capacity of water
_C_H = 1.5E-3 #Dimensionless Bulk transfer coefficient of heat. Arguably a bit high for ocean, and this value varies over land in reality
beta_ocn = 0.98 #Dimensionless The ratio C_E/C_H for ocean, close to 1 since the ocean is saturated
beta_lnd = 0.001 #Dimensionless The ratio C_E/C_H for land, close to 0 since there's no vegetation/soil to trap moisture
_lambda_p = 3 #Dimensionless Constant defining the power decay of specific humidity with pressure
_u_ref = 5 #m s^-1 Wind speed at reference height for use in turbulent flux calculations

## Radiation
def stefanBoltzman(T:float|ArrayLike[float]) -> float|ArrayLike[float]:
    """
    F = sigma * T ** 4
    """
    return sigma * T**4

def layerProperties(P_bot:float|ArrayLike[float], P_top:float|ArrayLike[float], T:float|ArrayLike[float], g:float) -> tuple[float|ArrayLike[float], float|ArrayLike[float]]:
    """
    Uses the hydrostatic equation (dP/dz = -rho g) to determine the vertical thickness of atmosphere between two pressure levels. Input should satisfy p2 < p1 so that p2 is higher in the column, otherwise a negative thickness will be provided. Also returns pressure at the middle of the column.
    """
    pBot_pa, pTop_pa = P_bot, P_top
    pMid = (pBot_pa + pTop_pa) / 2 #Pa
    rhoMid = pMid / (_R_d * T) #kg m^-3
    Ls = -rhoMid * g / (pTop_pa - pBot_pa) #m
    return Ls, pMid

def layerQ(Q_surf:float, P_atm:ArrayLike, lambda_p:float = _lambda_p) -> ArrayLike:
    """
    Follows equation 8b of https://doi.org/10.1175/1520-0450(2000)039%3C1059:EMPUAM%3E2.0.CO;2 to give a column of specific humidity values (kg kg^-1) from the surface humidity and column pressure values.
    """
    return Q_surf * (P_atm / P_atm[0])**lambda_p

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
    Fetches relevant data from the HITRAN API (HAPI) and prepares a function for retrieving particular values stored in 
    """
    hitranRoot = os.path.join(os.path.expanduser('~'), 'hitran-api_data')
    hapi.db_begin(hitranRoot)
    hapi.fetch('H2O',1,1,nu_min,nu_max)
    hapi.fetch('CO2',1,1,nu_min,nu_max)

    global getAbsCoeffs
    getAbsCoeffs = functools.partial(hapi.absorptionCoefficient_Lorentz, WavenumberRange=(nu_min, nu_max), WavenumberStep=nu_step, HITRAN_units=False) # HITRAN_units=False means coefficients will be in cm^-1, as required by hapi.absorptionspectrum

    global hapiStarted
    hapiStarted = True

def netAbs(T_emission:float, T_atm:float, P_atm:float, L:float, co2:float, Q:float) -> tuple[float, float]:
    """
    Calculates the absorption coefficient for a layer of the atmosphere. Uses Lorentz absorption coefficients in Beer's Law (I = I_0 * e**(-mu * d)), following section 4.4 of the Hitran documentation (https://hitran.org/static/hapi/hapi_manual.pdf)
    """
    if not hapiStarted:
        hapiInit()

    P_atm *= paToAtm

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

    absorption = np.zeros((2, len(T_layers))) # Rows are long- and shortwave radiation respectively. Columns are layer.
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
    Computes the net latent heat flux at each level of the atmosphere caused by the ith layer, which has temperature T_i. Also returns the radiation emitted by layer i that is incident on the surface. Since the surface is assumed to be a perfect emitter of longwave(-ish) radiation, Kirchoff's Law says it will also fully absorb this flux, simplifying things considerably.
    """
    lw_eachDirection = stefanBoltzman(T_i)

    if i > 0:
        bot, lw_toSurf = columnRad_fromEnd(A[:i], lw_eachDirection)
    else:
        bot = []
        lw_toSurf = lw_eachDirection

    mid = [-2 * lw_eachDirection]

    if i < len(A):
        top, _ = columnRad_fromEnd(A[i:], lw_eachDirection)
    else:
        top = []

    lw_byLayer = np.array(bot + mid + top)
    return lw_byLayer, lw_toSurf


## Turbulence & Moisture
# Turbulent fluxes are largely taken from https://doi.org/10.1175/1520-0469(1992)049%3C2183:SOTBTC%3E2.0.CO;2
# Does not assume life actually exists, so evaporation over land is very tiny with the idea that runoff is near-instant. This leads to a big P-E discrepancy between ocean and land, and a resultant difference of latent heat flux.
def clausiusClapeyron(T:float|ArrayLike, L:float = _L_v, R_v:float = _R_v, e_0:float = 6.113, T_0:float = 273.15) -> float|ArrayLike:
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

def idealGasLaw(P:ArrayLike[float]|float|None = None, rho:ArrayLike[float]|float|None = None, T:ArrayLike[float]|float|None = None, Q:ArrayLike[float]|float|None = None, R_d:float = _R_d, R_v:float = _R_v) -> ArrayLike[float]|float:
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

    q_s = satVapourPressure(T_surf, P_surf) #kg kg^-1

    return Cp * rho * C_E * u_ref * (q_s - Q_surf)

def precipitation(T_atm:ArrayLike, Q_surf:float, P_atm:ArrayLike, g:float, r_c:float=0.7, tau_c:float = 43200, lambda_p:float = _lambda_p) -> float:
    """
    Computes precipitation rate in kg m^-2s^-1. Uses the Betts-Miller parameterization, which is the ISCA precipitation scheme (https://execlim.github.io/Isca/modules/convection_simple_betts_miller.html, https://doi.org/10.1175/JAS3935.1)
    """
    # W = 1/g * np.trapezoid(Q_atm, P_atm) #kg m^-2
    W = Q_surf * P_atm[0] / (g * (lambda_p + 1)) #kg m^-2 With the simple, power-law distribution of water vapour, the integral can be solved analytically

    Q_star = satVapourPressure(T_atm, P_atm) #kg kg^-1
    q_star = Q_star / (1 + Q_star) #kg kg^-1

    W_star = 1/g * np.trapezoid(q_star, P_atm) #kg m^-2

    P = max(0, W - r_c * W_star)/tau_c #kg m^-2 s^-1

    return P

## Case setup
def surfGravity(M:float|ArrayLike[float], r:float|ArrayLike[float]) -> float|ArrayLike[float]:
    """
    Get's surface gravity based on planetary mass and the gravitational shell theorem (g = GM/r**2). Used in the hydrostatic equation when determining atmospheric thickness. Output is in m s^-2.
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
    P_surf = linearSample(range_pSurf)

    g = surfGravity(M, r)

    if n > 1:
        def hstackPrep(arrIn):
            return np.transpose(np.atleast_2d(arrIn))

        bigOutArr = np.hstack((hstackPrep(s0), hstackPrep(A_ocn), hstackPrep(A_lnd), hstackPrep(g), hstackPrep(co2), hstackPrep(P_surf)))
        return bigOutArr

    return {'s0':s0, 'A_ocn':A_ocn, 'A_lnd':A_lnd, 'g':g, 'co2':co2, 'P_surf':P_surf}

def makeLayers(P_surf:float, nLayers:int=4, pFactor:float=0.75) -> ArrayLike[float]:
    """
    Makes nLayers layers spaced in pressure by a factor of pFactor, which must be in the range (0,1). Returns the thickness and mean pressure of each layer.
    """
    ps = P_surf * np.logspace(0, nLayers, nLayers+1, base=pFactor) #atm Pressure at layer bounds. Sequence is [P_surf, 0.75 * P_surf, 0.75**2 * P_surf, ...]. Goes for nLayers+1 elements

    return ps


## Box Model
def boxModelIter(params:dict, init:dict, A_all:ArrayLike|None = None, timestep:float = 43200) -> tuple[dict,ArrayLike]:
    """
    Iterates forward following the system of differential equations.

    Params will have keys s0, A_ocn, A_lnd, g, co2, and P_surf. init will have keys T_atm (list), T_lnd, T_ocn, Q_atm, and Q_surf
    """
    P_atm = makeLayers(init['P_surf'])
    Q_atm = layerQ(params['Q_surf'], P_atm)

    if A_all is None:
        T_emissions = [params['T_stellar'], init['T_lnd'], init['T_ocn']] + init['T_atm'].tolist()
        A_all = absFromComposition(P_atm, init['T_atm'], T_emissions, params['co2'], Q_atm, params['g']) # Array with 2 rows representing A_SW and A_LW, and columns representing atmosphere slabs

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
    lw_atmFromAtm = np.zeros(len(init['T_atm'])) #W m^-2 To be filled with net flux from intra-atmospheric longwave emissions
    lw_surfFromAtm = 0 #W m^-2 To be filled with net downward longwave flux from the atmosphere
    for i, (A_i, T_i) in enumerate(zip(A_all[2:], init['T_atm'])):
        lw_atmFromI, lw_surfFromI = columnRad_fromAtm(A_i, i, T_i)
        lw_atmFromAtm += lw_atmFromI
        lw_surfFromAtm += lw_surfFromI

    # Moisture and turbulent heat fluxes
    rho_surf = idealGasLaw(init['P_surf'], T = params['T_atm'][0], Q = params['Q_surf']) #kg m^-3 Density of the surface layer, used as rho_ref for turbulent fluxes
    Cp = moistHeatCapacity(params['Q_surf']) #J kg^-1 K^-1
    evap_lnd = evaporation(params['T_lnd'], init['P_surf'], params['Q_surf'], _u_ref, rho_surf, Cp) #kg m^-2 s^-1 Evaporative moisture flux over land
    evap_ocn = evaporation(params['T_ocn'], init['P_surf'], params['Q_surf'], _u_ref, rho_surf, Cp, lnd=False) #kg m^-2 s^-1 Evaporative moisture flux over ocean
    precip = precipitation(params['T_atm'], params['Q_surf'], P_atm, params['g']) #kg m^-2 s^-1 Precipitation flux over land

    moistureFlux_lnd = evap_lnd - precip #kg m^-2 s^-1 Net flux of moisture into the atmosphere over land
    moistureFlux_ocn = evap_ocn - precip #kg m^-2 s^-1 Net flux of moisture into the atmosphere over ocean

    QL_lnd = evap_lnd * _L_v #W m^-2 Latent heat flux into the atmosphere over land. Precipitation all runs, off, so this is only evaporation-based. Will be tiny, but needed for closure
    QL_ocn = evap_ocn * _L_v #W m^-2 Latent heat flux into the atmosphere over ocean. Likely a significant flux since evaporation is supplied by infinite water

    QH_lnd = sensibleHeat(params['T_lnd'], params['T_atm'][0], 5, _u_ref, Cp) #W m^-2 Sensible heat flux into the atmosphere over land
    QH_ocn = sensibleHeat(params['T_ocn'], params['T_atm'][0], 5, _u_ref, Cp) #W m^-2 Sensible heat flux into the atmosphere over ocean

    # Derive masses to multiply fluxes by
    m_colLnd = init['P_surf'] * init['A_lnd'] / init['g'] #kg Mass of atmosphere over land
    m_colOcn = init['P_surf'] * init['A_ocn'] / init['g'] #kg Mass of atmosphere over ocean

    A_tot = init['A_lnd'] + init['A_ocn'] #m^2 Total planetary surface area

    P_atmExtended = np.append(P_atm, 0)
    m_atm = (P_atmExtended[:-1] - P_atmExtended[1:]) * A_tot / init['g'] #kg Mass of each atmospheric layer

    W = params['Q_surf'] * P_atm[0] / (init['g'] * (_lambda_p + 1)) #kg m^-2 Column integrated water vapour

    mQ_colLnd = W * init['A_lnd'] #kg Total water vapour over land
    mQ_colOcn = W * init['A_ocn'] #kg Total water vapour over ocean

    # Apply fluxes to model state
    outState = deepcopy(init) # To be adjusted by fluxes
    # TODO Apply net fluxes by box


    return outState, A_all

def boxModel(n:int, outDir:str):
    """
    Driver for the box model
    """

    # TODO Use monteCarloParams() to set up n cases

    # TODO Use boxModelIter() to iterate forward until equilibrium or some cap of timesteps
