# coding:utf-8
"""
Compute geostrophic wind, wind direction (angle), curvature of the flow,
and save curvature fields to NetCDF for each year.

Major steps
-----------
1) Read smoothed geopotential height (hgt) from NetCDF for a given year.
2) Compute geostrophic wind (ug, vg) from hgt gradients (finite differences).
3) Compute wind direction angle at each grid point (0..2π).
4) Estimate curvature along local flow direction via bilinear interpolation.
5) Save curvature fields to a new NetCDF file for the year.

Notes
-----
- Units assumed:
  * hgt: meters (geopotential height)
  * lat/lon: degrees
  * distance(): meters, Earth radius ~ 6371 km
  * ug, vg returned in m s^-1 (factor 9.8 converts m^2 s^-2 to m s^-1 via g)
- The labeling/region growing uses recursion and global state (mask/counter).
"""

import netCDF4 as nc
from netCDF4 import Dataset
from netCDF4 import num2date
import numpy as np
from math import cos, sin, sqrt, atan




def distance( lon1, lat1, lon2, lat2 ):
   """
    Great-circle *approx* distance between two nearby lat/lon points (meters),
    using a simple planar approximation at latitude lat1.

    Parameters
    ----------
    lon1, lat1, lon2, lat2 : float (degrees)

    Returns
    -------
    float : distance in meters
    """
    Re = 6371*1000
    pi = 3.1415926535897
    Lx = Re * cos( lat1 * pi/180 ) * abs(( lon2 - lon1 ) * pi/180);
    Ly = Re * (abs( lat2 - lat1 ) * pi/180);
    L  = sqrt( Lx*Lx + Ly*Ly );
    return L


def calculate_geowind(hgt_using, lat_using ,lon_using):

    """
    Compute geostrophic wind (ug, vg) on a lat/lon grid using centered
    finite differences of geopotential height (hgt).

    ug = -(1/f) * dPhi/dy,  vg = (1/f) * dPhi/dx, where Phi = g * hgt
    (this function computes using hgt then multiplies by g=9.8 at the end)

    Parameters
    ----------
    hgt_using : 2D array [lat, lon]  (meters)
    lat_using : 1D array [lat]       (degrees North)
    lon_using : 1D array [lon]       (degrees East)

    Returns
    -------
    (ug, vg) : tuple of 2D arrays (m s^-1)
    """

    dims   = hgt_using.shape
    dPhi_x = np.empty((dims[0], dims[1]), dtype=float)
    dPhi_y = np.empty((dims[0], dims[1]), dtype=float)
    dx     = np.empty((dims[0], dims[1]), dtype=float)
    dy     = np.empty((dims[0], dims[1]), dtype=float)
    ug     = np.empty((dims[0], dims[1]), dtype=float)
    vg     = np.empty((dims[0], dims[1]), dtype=float)
    f      = np.empty((dims[0]), dtype=float)

    pi = 3.1415926535897
    omega = 7.292 * 0.00001 # Earth's angular velocity (s^-1)

    # Coriolis parameter varies with latitude: f = 2Ω sin φ
    for i in range(0,dims[0]):
        f[i] = 2* omega * sin(lat_using[i]*pi/180)

    # Zonal gradient: centered difference for interior, forward/backward at edges
    for i in range(0,dims[0]):
        for j in range(1,dims[1]-1):
            dPhi_x[i,j] = hgt_using[i,j+1] - hgt_using[i,j-1]
            dx[i,j] = distance( lon_using[j+1], lat_using[i], lon_using[j-1], lat_using[i] )
    for i in range(0,dims[0]):
        j = 0
        dPhi_x[i,j] = hgt_using[i,j+1] - hgt_using[i,j]
        dx[i,j] = distance( lon_using[j+1], lat_using[i], lon_using[j], lat_using[i] )
    for i in range(0,dims[0]):
        j = dims[1]-1
        dPhi_x[i,j] = hgt_using[i,j] - hgt_using[i,j-1]
        dx[i,j] = distance( lon_using[j], lat_using[i], lon_using[j-1], lat_using[i] )

    # Meridional gradient: centered difference for interior, forward/backward at edges
    for i in range(1,dims[0]-1):
        for j in range(0,dims[1]):
            dPhi_y[i,j] = hgt_using[i+1,j] - hgt_using[i-1,j]
            dy[i,j] = distance( lon_using[j], lat_using[i+1], lon_using[j], lat_using[i-1] )
    for j in range(0,dims[1]):
        i = 0
        dPhi_y[i,j] = hgt_using[i+1,j] - hgt_using[i,j]
        dy[i,j] = distance( lon_using[j], lat_using[i+1], lon_using[j], lat_using[i] )
    for j in range(0,dims[1]):
        i = dims[0]-1
        dPhi_y[i,j] = hgt_using[i,j] - hgt_using[i-1,j]
        dy[i,j] = distance( lon_using[j], lat_using[i], lon_using[j], lat_using[i-1] )

    # Geostrophic wind (using hgt differences; multiply by g=9.8 later)
    for i in range(0,dims[0]):
        for j in range(0,dims[1]):
            ug[i,j] = -1/f[i]*dPhi_y[i,j]/dy[i,j]
            vg[i,j] =  1/f[i]*dPhi_x[i,j]/dx[i,j]

    return (ug*9.8, vg*9.8)



def calculate_wind_angle(u, v):

    """
    Compute wind direction angle at each grid point in [0, 2π),
    using manual quadrant handling.

    Parameters
    ----------
    u, v : 2D arrays (m s^-1)

    Returns
    -------
    wind_angle : 2D array (radians), 0 along +y (v>0), increasing clockwise per code logic
    """

    pi = 3.1415926535897
    dims = u.shape
    wind_angle = np.zeros((dims[0], dims[1]), dtype=float)

    for i in range(0,dims[0]):
        for j in range(0,dims[1]):
            if u[i,j]>0 and v[i,j]>0:
                wind_angle[i,j] = atan(u[i,j]/v[i,j])
            if u[i,j]<0 and v[i,j]>0:
                wind_angle[i,j] = atan(u[i,j]/v[i,j])+2*pi
            if u[i,j]<0 and v[i,j]<0:
                wind_angle[i,j] = atan(u[i,j]/v[i,j])+pi
            if u[i,j]>0 and v[i,j]<0:
                wind_angle[i,j] = atan(u[i,j]/v[i,j])+pi
            if u[i,j]==0 and v[i,j]>0:
                wind_angle[i,j] = 0
            if u[i,j]>0 and v[i,j]==0:
                wind_angle[i,j] = 0.5*pi
            if u[i,j]==0 and v[i,j]<0:
                wind_angle[i,j] = pi
            if u[i,j]<0 and v[i,j]==0:
                wind_angle[i,j] = 1.5*pi
    return wind_angle


def bilinear_interpolation1(LB, RB, LT, RT, dx, dy):
    """
    Basic bilinear interpolation on a unit cell (no angle wrap handling).
    Corner order:
        LB = (0,0), RB = (1,0), LT = (0,1), RT = (1,1)
    dx, dy in [0,1].
    """
    return LB * (1 - dx) * (1 - dy) + RB * dx * (1 - dy) + LT * (1 - dx) * dy + RT * dx * dy


def bilinear_interpolation(LB,RB,LT,RT,dx,dy):
    """
    Bilinear interpolation for angles (radians) with simple wrap-around handling
    near 0 / 2π. If corners straddle the 0/2π seam, subtract 2π from the large
    angles to avoid spurious jumps before interpolation.
    """
    pi = 3.1415926535897
    points = ([LB, RB, LT, RT])
    flag1 = False
    flag2 = False
    for x in range(0,4):
        if points[x] <= 2.5*pi and points[x]>= (300.0/180*pi):
            flag1 = True
    for x in range(0,4):
        if points[x] <= (60.0/180*pi) and points[x]>= 0:
            flag2 = True


    if flag1 and flag2:
        #print("org",points)
        for x in range(0,4):
            if points[x] <= 2.5*pi and points[x]>= (300/180*pi):
                points[x] = points[x] - 2*pi
        #print("new",points)

    res = points[0]*(1-dx)*(1-dy) + points[1]*dx*(1-dy) + points[2]*(1-dx)*dy + points[3]*dx*dy
    return res




def calculate_curvature(wind_angle, ug, vg):

    """
    Compute curvature along the local flow direction using bilinear
    interpolation of wind angles up- and downstream by a fixed step L (grid units).

    The algorithm infers a direction (dx, dy) based on the angle's quadrant,
    then samples two points ±L along (dx, dy), interpolates the angles at
    those points, and estimates curvature ~ (theta1 - theta2) / (2L).

    Parameters
    ----------
    wind_angle : 2D array (radians)
    ug, vg     : 2D arrays (m s^-1), used for special cases where a component is zero

    Returns
    -------
    curvature : 2D array (units: rad per degree)
    """

    pi = 3.1415926535897
    dims  = wind_angle.shape
    curvature = np.zeros((dims[0], dims[1]), dtype=float)


    #L = 1  # displacement in grid units for angle sampling
    # Skip outermost ring (needs neighbors for interpolation)
    L = 1
    for i in range(1,dims[0]-1):
        for j in range(1,dims[1]-1):
            #if ug[i,j]>0 and vg[i,j]>0 :
            if wind_angle[i,j]>0 and wind_angle[i,j]<0.5*pi :
                angle = wind_angle[i,j]
                dx = L*sin(angle)
                dy = L*cos(angle)

                theta1 =  bilinear_interpolation(wind_angle[i,j],wind_angle[i,j+1],wind_angle[i+1,j],wind_angle[i+1,j+1],dx,dy)
                theta2 =  bilinear_interpolation(wind_angle[i-1,j-1],wind_angle[i-1,j],wind_angle[i,j-1],wind_angle[i,j],1-dx,1-dy)
                if abs(theta1 - theta2) > 150*pi/180:
                    if abs(theta2) > 320/180*pi:
                        theta2 -= 2*pi
                    if abs(theta1) > 320/180*pi:
                        theta1 -= 2*pi
                    #cnt += 1    
                curvature[i,j] = (theta1 - theta2)/(2*L)
            
            #if ug[i,j]<0 and vg[i,j]>0 :
            if wind_angle[i,j]<2*pi and wind_angle[i,j]>1.5*pi :
                angle = wind_angle[i,j] - 3*pi/2
                dx = L*cos(angle)
                dy = L*sin(angle)

                theta1 =  bilinear_interpolation(wind_angle[i,j-1],wind_angle[i,j],wind_angle[i+1,j-1],wind_angle[i+1,j],1-dx,dy)
                theta2 =  bilinear_interpolation(wind_angle[i-1,j],wind_angle[i-1,j+1],wind_angle[i,j],wind_angle[i,j+1],dx,1-dy)
                if abs(theta1 - theta2) > 150*pi/180:
                    if abs(theta2) > 320/180*pi:
                        theta2 -= 2*pi
                    if abs(theta1) > 320/180*pi:
                        theta1 -= 2*pi
                    #print((theta1 - theta2))
                    #cnt += 1   
                curvature[i,j] = (theta1 - theta2)/(2*L)
            
            #if ug[i,j]<0 and vg[i,j]<0 :
            if wind_angle[i,j]<1.5*pi and wind_angle[i,j]>1*pi :
                angle = wind_angle[i,j] - pi
                dx = L*sin(angle)
                dy = L*cos(angle)

                theta1 =  bilinear_interpolation(wind_angle[i,j],wind_angle[i,j+1],wind_angle[i+1,j],wind_angle[i+1,j+1],dx,dy)
                theta2 =  bilinear_interpolation(wind_angle[i-1,j-1],wind_angle[i-1,j],wind_angle[i,j-1],wind_angle[i,j],1-dx,1-dy)
                curvature[i,j] = -(theta1 - theta2)/(2*L)

            #if ug[i,j]>0 and vg[i,j]<0 :
            if wind_angle[i,j]<1*pi and wind_angle[i,j]>0.5*pi :
                angle = wind_angle[i,j] - pi/2
                dx = L*cos(angle)
                dy = L*sin(angle)

                theta1 =  bilinear_interpolation(wind_angle[i,j-1],wind_angle[i,j],wind_angle[i+1,j-1],wind_angle[i+1,j],1-dx,dy)
                theta2 =  bilinear_interpolation(wind_angle[i-1,j],wind_angle[i-1,j+1],wind_angle[i,j],wind_angle[i,j+1],dx,1-dy)
                curvature[i,j] = -(theta1 - theta2)/(2*L)

            if ug[i,j]>0 and vg[i,j]==0 :
                dx = L*1
                dy = L*0
                theta1 =  bilinear_interpolation(wind_angle[i,j],wind_angle[i,j+1],wind_angle[i+1,j],wind_angle[i+1,j+1],dx,dy)
                theta2 =  bilinear_interpolation(wind_angle[i-1,j-1],wind_angle[i-1,j],wind_angle[i,j-1],wind_angle[i,j],1-dx,1-dy)
                curvature[i,j] = (theta1 - theta2)/(2*L)

            if ug[i,j]==0 and vg[i,j]>0 :
                dx = L*0
                dy = L*1

                theta1 =  bilinear_interpolation(wind_angle[i,j-1],wind_angle[i,j],wind_angle[i+1,j-1],wind_angle[i+1,j],1-dx,dy)
                theta2 =  bilinear_interpolation(wind_angle[i-1,j],wind_angle[i-1,j+1],wind_angle[i,j],wind_angle[i,j+1],dx,1-dy)
                curvature[i,j] = (theta1 - theta2)/(2*L)

            if ug[i,j]<0 and vg[i,j]==0 :
                dx = L*1
                dy = L*0
                theta1 =  bilinear_interpolation(wind_angle[i,j],wind_angle[i,j+1],wind_angle[i+1,j],wind_angle[i+1,j+1],dx,dy)
                theta2 =  bilinear_interpolation(wind_angle[i-1,j-1],wind_angle[i-1,j],wind_angle[i,j-1],wind_angle[i,j],1-dx,1-dy)
                curvature[i,j] = -(theta1 - theta2)/(2*L)

            if ug[i,j]==0 and vg[i,j]<0 :
                dx = L*0
                dy = L*1

                theta1 =  bilinear_interpolation(wind_angle[i,j-1],wind_angle[i,j],wind_angle[i+1,j-1],wind_angle[i+1,j],1-dx,dy)
                theta2 =  bilinear_interpolation(wind_angle[i-1,j],wind_angle[i-1,j+1],wind_angle[i,j],wind_angle[i,j+1],dx,1-dy)
                curvature[i,j] = -(theta1 - theta2)/(2*L)
    #print(cnt)
    return curvature





            
                


# ----------------- Spatial subset for processing -----------------
specific_lat_begin = 30
specific_lat_end   = 90
specific_lon_begin = 50
specific_lon_end   = 180

# ----------------- Main processing loop by year ------------------
for iyear in range(1980, 2023 + 1):
    print(iyear)

    # Input smoothed hgt file and output curvature file for this year
    interp_name = "../data/01smooth_hgt/smooth_hgt_" + str(iyear) + ".nc"
    curv_name   = "../data/02curvature/curvature" + str(iyear) + ".nc"

    # Open input file
    nc_obj = Dataset(interp_name)
    lat = nc_obj.variables['lat'][:][::-1]    # reverse latitude (e.g., to make 90N first)
    lon = nc_obj.variables['lon'][:]
    curv = nc_obj.variables['hgt'][:]          # [time, lat, lon]
    t   = nc_obj.variables['time']
    time = t[:]
    curv = curv[:, ::-1, :]                     # align curv with reversed lat
    UTC = num2date(time, t.units)

    dims = curv.shape  # (nt, nlat, nlon)

    # Indices for the requested lat/lon box
    lat_begin = np.where(lat == specific_lat_begin)
    lat_end   = np.where(lat == specific_lat_end)
    lon_begin = np.where(lon == specific_lon_begin)
    lon_end   = np.where(lon == specific_lon_end)

    # Subset coordinate arrays
    lon_using = lon[int(lon_begin[0]):int(lon_end[0]) + 1]
    lat_using = lat[int(lat_begin[0]):int(lat_end[0]) + 1]

    # (Optional) slightly larger box (unused in current geowind call)
    lon_using_big = lon[int(lon_begin[0]) - 1:int(lon_end[0]) + 2]
    lat_using_big = lat[int(lat_begin[0]) - 1:int(lat_end[0]) + 2]

    # Allocate output curvature array on the subset domain
    curvature_all = curv[:, int(lat_begin[0]):int(lat_end[0]) + 1, int(lon_begin[0]):int(lon_end[0]) + 1]

    # Process each time slice
    for ttt in range(dims[0]):
        print(ttt)

        # curv subset for this time
        curv_using = curv[ttt, int(lat_begin[0]):int(lat_end[0]) + 1, int(lon_begin[0]):int(lon_end[0]) + 1]

        # Compute geostrophic wind on the subset domain
        # (ug, vg) = calculate_geowind(curv_using_big, lat_using_big ,lon_using_big)  # not used
        (ug, vg) = calculate_geowind1(curv_using, lat_using, lon_using)

        # Wind direction angle (0..2π)
        wind_angle = calculate_wind_angle(ug, vg)

        # Curvature field
        curvature = calculate_curvature1(wind_angle, ug, vg)

        # Save to the curvature array for this timestep
        curvature_all[ttt, :, :] = curvature



    # ----------------- Write output NetCDF -----------------
    nc_pro = nc.Dataset(curv_name, 'w', format='NETCDF4')

    time_n = dims[0]
    (lat_n,) = lat_using.shape
    (lon_n,) = lon_using.shape

    # Dimensions
    nc_pro.createDimension('time', time_n)
    nc_pro.createDimension('lat', lat_n)
    nc_pro.createDimension('lon', lon_n)

    # Variables
    lat_var = nc_pro.createVariable('lat',  np.float64, ('lat',))
    lon_var = nc_pro.createVariable('lon',  np.float64, ('lon',))
    time_var = nc_pro.createVariable('time', np.float64, ('time',))
    curv_var  = nc_pro.createVariable('curv',  np.float64, ('time', 'lat', 'lon',))

    # Metadata
    lat_var.units = 'degrees_north'
    lon_var.units = 'degree_east'
    time_var.units = 'hours since 1900-01-01 00:00:0.0'
    curv_var.units  = 'rad/degree'  

    # Write data
    nc_pro.variables['time'][:] = time
    nc_pro.variables['lat'][:]  = lat_using
    nc_pro.variables['lon'][:]  = lon_using
    nc_pro.variables['curv'][:, :, :] = curvature_all[:, :, :]  
    nc_pro.close()
