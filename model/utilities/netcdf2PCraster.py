# netcdf2PCraster.py - 最终修正版（支持投影转换、MaskedArray、降序坐标）
import subprocess
import netCDF4 as nc
import os
import numpy as np
from scipy.interpolate import griddata
from pyproj import Transformer
from math import *

filecache = {}

def netcdf2pcrInit(self, pcr, forcing):
    # 获取克隆地图属性
    attrClone = getMapAttributesALL(self.clonefile)
    cellsizeClone = attrClone['cellsize']
    rowsClone = attrClone['rows']
    colsClone = attrClone['cols']
    xULClone = attrClone['xUL']
    yULClone = attrClone['yUL']
    
    # 读取配置的投影
    inProj = getattr(self, forcing + 'InProj')
    outProj = getattr(self, forcing + 'OutProj')
    need_transform = (inProj != outProj) and (inProj != "rotated")
    
    if need_transform:
        transformer_fwd = Transformer.from_crs(outProj, inProj, always_xy=True)   # 模型 -> NetCDF
        transformer_back = Transformer.from_crs(inProj, outProj, always_xy=True) # NetCDF -> 模型
    else:
        transformer_fwd = transformer_back = None
    
    # 打开 NetCDF
    f = nc.Dataset(getattr(self, forcing + 'NC'))
    filecache[getattr(self, forcing + 'NC')] = f
    
    # 模型四个角点（模型投影坐标）
    xURClone = xULClone + cellsizeClone * colsClone
    yURClone = yULClone
    xLLClone = xULClone
    yLLClone = yULClone - cellsizeClone * rowsClone
    xLRClone = xURClone
    yLRClone = yLLClone
    
    # 将模型角点转换到 NetCDF 投影（用于裁剪）
    if need_transform:
        xUL_in, yUL_in = transformer_fwd.transform(xULClone, yULClone)
        xUR_in, yUR_in = transformer_fwd.transform(xURClone, yURClone)
        xLL_in, yLL_in = transformer_fwd.transform(xLLClone, yLLClone)
        xLR_in, yLR_in = transformer_fwd.transform(xLRClone, yLRClone)
    else:
        xUL_in, yUL_in = xULClone, yULClone
        xUR_in, yUR_in = xURClone, yURClone
        xLL_in, yLL_in = xLLClone, yLLClone
        xLR_in, yLR_in = xLRClone, yLRClone
    
    # 读取 NetCDF 坐标变量
    xVar = f.variables[getattr(self, forcing + 'VarX')][:]
    yVar = f.variables[getattr(self, forcing + 'VarY')][:]
    
    # 处理 MaskedArray
    if isinstance(xVar, np.ma.MaskedArray):
        xVar = xVar.filled(np.nan)
    if isinstance(yVar, np.ma.MaskedArray):
        yVar = yVar.filled(np.nan)
    
    # 确保为 float64
    xVar = xVar.astype(np.float64)
    yVar = yVar.astype(np.float64)

    # 检测 y 轴方向
    y_is_descending = (yVar[0] > yVar[-1]) if len(yVar) > 1 else False

    # 计算 NetCDF 像元大小（正值）
    cellsizeInput = abs(yVar[1] - yVar[0]) if len(yVar) > 1 else 1.0
    
    # 确定裁剪范围（添加 2 个像元缓冲区）
    xmin_in = min(xUL_in, xLL_in, xUR_in, xLR_in) - 2 * cellsizeInput
    xmax_in = max(xUL_in, xLL_in, xUR_in, xLR_in) + 2 * cellsizeInput
    ymin_in = min(yUL_in, yLL_in, yUR_in, yLR_in) - 2 * cellsizeInput
    ymax_in = max(yUL_in, yLL_in, yUR_in, yLR_in) + 2 * cellsizeInput
    
    # 计算索引（处理降序）
    if y_is_descending:
        yIdxSta = np.argmin(abs(yVar - ymax_in))
        yIdxEnd = np.argmin(abs(yVar - ymin_in))
    else:
        yIdxSta = np.argmin(abs(yVar - ymin_in))
        yIdxEnd = np.argmin(abs(yVar - ymax_in))
    xIdxSta = np.argmin(abs(xVar - xmin_in))
    xIdxEnd = np.argmin(abs(xVar - xmax_in))
    
    # 确保索引有效
    yIdxSta, yIdxEnd = sorted([yIdxSta, yIdxEnd])
    xIdxSta, xIdxEnd = sorted([xIdxSta, xIdxEnd])
    
    # 裁剪坐标
    x = xVar[xIdxSta:xIdxEnd+1]
    y = yVar[yIdxSta:yIdxEnd+1]
    x, y = np.meshgrid(x, y)
    
    # 如果需要投影转换，将 NetCDF 坐标转换到模型投影
    if need_transform:
        # 安全投影转换函数
        def safe_transform(trans, x_arr, y_arr):
            x_arr = np.asarray(x_arr, dtype=np.float64)
            y_arr = np.asarray(y_arr, dtype=np.float64)
            x_out = np.full_like(x_arr, np.nan)
            y_out = np.full_like(y_arr, np.nan)
            valid = ~(np.isnan(x_arr) | np.isnan(y_arr))
            if np.any(valid):
                x_out[valid], y_out[valid] = trans.transform(x_arr[valid], y_arr[valid])
            return x_out, y_out
        
        x_flat = x.flatten()
        y_flat = y.flatten()
        x_proj, y_proj = safe_transform(transformer_back, x_flat, y_flat)
        x = x_proj.reshape(x.shape)
        y = y_proj.reshape(y.shape)
    
    # 展平保存
    setattr(self, forcing + 'x', np.asarray(x).ravel())
    setattr(self, forcing + 'y', np.asarray(y).ravel())
    
    # 保存切片索引
    setattr(self, forcing + 'xIdxSta', xIdxSta)
    setattr(self, forcing + 'xIdxEnd', xIdxEnd)
    setattr(self, forcing + 'yIdxSta', yIdxSta)
    setattr(self, forcing + 'yIdxEnd', yIdxEnd)
    
    # 构建模型网格（像元中心）
    xi = np.arange(xULClone + cellsizeClone * 0.5,
                   xULClone + cellsizeClone * 0.5 + colsClone * cellsizeClone,
                   cellsizeClone)
    yi = np.arange(yULClone + cellsizeClone * 0.5 - rowsClone * cellsizeClone,
                   yULClone + cellsizeClone * 0.5,
                   cellsizeClone)
    yi = np.flipud(yi)
    xi, yi = np.meshgrid(xi, yi)
    setattr(self, forcing + 'xi', xi)
    setattr(self, forcing + 'yi', yi)

def netcdf2pcrDynamic(self, pcr, forcing):
    f = filecache.get(getattr(self, forcing + 'NC'))
    if f is None:
        f = nc.Dataset(getattr(self, forcing + 'NC'))
        filecache[getattr(self, forcing + 'NC')] = f

    idx = nc.date2index(self.curdate, f.variables['time'], select='exact')

    z_raw = f.variables[getattr(self, forcing + 'VarName')][
        idx,
        getattr(self, forcing + 'yIdxSta'):(getattr(self, forcing + 'yIdxEnd') + 1),
        getattr(self, forcing + 'xIdxSta'):(getattr(self, forcing + 'xIdxEnd') + 1)
    ]
    z_raw = np.asarray(z_raw).ravel()

    factor = getattr(self, forcing + 'Factor')
    z_before = np.where(z_raw <= -9999, np.nan, z_raw)
    z = z_before * factor

    valid = ~np.isnan(z)
    x = getattr(self, forcing + 'x')[valid]
    y = getattr(self, forcing + 'y')[valid]
    z = z[valid]

    if len(x) == 0:
        print(f"[{forcing}] 警告：无有效数据，使用 0")
        zi = np.zeros(getattr(self, forcing + 'xi').shape)
    else:
        zi = griddata((x, y), z,
                      (getattr(self, forcing + 'xi'), getattr(self, forcing + 'yi')),
                      method=getattr(self, forcing + 'Method'))
        zi = np.where(np.isnan(zi), 0, zi)

    return pcr.numpy2pcr(pcr.Scalar, zi, -9999)

def netcdf2pcrTimeIdx(self, pcr, forcing):
    f = filecache.get(getattr(self, forcing + 'NC'))
    if f is None:
        f = nc.Dataset(getattr(self, forcing + 'NC'))
        filecache[getattr(self, forcing + 'NC')] = f
    idx = nc.date2index(self.curdate, f.variables['time'], select='exact')
    setattr(self, forcing + 'TimeIdx', idx)

def getMapAttributesALL(cloneMap):
    cOut, _ = subprocess.Popen(
        f'mapattr -p {cloneMap}',
        stdout=subprocess.PIPE, stderr=open(os.devnull, 'w'), shell=True
    ).communicate()
    parts = cOut.split()
    return {
        'cellsize': float(parts[7]),
        'rows': int(float(parts[3])),
        'cols': int(float(parts[5])),
        'xUL': float(parts[17]),
        'yUL': float(parts[19])
    }

def getConfigNetcdf(self, config, forcing, section):
    forcing_lower = forcing.lower()
    setattr(self, forcing + 'NC', config.get(section, forcing_lower + 'Netcdf'))
    netcdfInput = config.get(section, forcing_lower + 'NetcdfInput').split(',')
    setattr(self, forcing + 'VarName', netcdfInput[0])
    setattr(self, forcing + 'VarX', netcdfInput[1])
    setattr(self, forcing + 'VarY', netcdfInput[2])
    setattr(self, forcing + 'Method', netcdfInput[3])
    setattr(self, forcing + 'Factor', float(netcdfInput[4]))
    setattr(self, forcing + 'InProj', netcdfInput[5])
    setattr(self, forcing + 'OutProj', netcdfInput[6])

def rotated_grid_transform(grid_in, option, SP_coor):
    # 保留但本版本不使用
    pass