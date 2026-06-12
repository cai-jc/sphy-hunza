# The Spatial Processes in HYdrology (SPHY) model:
# A spatially distributed hydrological model 
# Copyright (C) 2013-2019  FutureWater
# Email: sphy@futurewater.nl
#
# Authors (alphabetical order):
# P. Droogers, J. Eekhout, W. Immerzeel, S. Khanal, A. Lutz, G. Simons, W. Terink
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.


# This model uses the sphy_config.cfg as configuration file.

import time, shutil, os, glob, configparser, sys, csv, math
# Add SPHY model directory to Python path for module imports
_SPHY_MODEL_DIR = r"D:\sphy\sphy3.0\SPHY-3.0"
if _SPHY_MODEL_DIR not in sys.path:
    sys.path.insert(0, _SPHY_MODEL_DIR)
import pandas as pd
import pcraster as pcr
import pcraster.framework as pcrm
import numpy as np
import os
import sys
import configparser
import logging

import os
import sys

# 自动获取当前 conda 环境根目录并设置 PROJ_LIB
conda_prefix = sys.prefix  # 等同于 C:\Users\17210\.conda\envs\sphy2
proj_lib_path = os.path.join(conda_prefix, 'Library', 'share', 'proj')
if os.path.exists(proj_lib_path):
    os.environ['PROJ_LIB'] = proj_lib_path
    print(f"PROJ_LIB 已设置为: {proj_lib_path}")
else:
    print(f"警告: 找不到 PROJ 数据库路径 {proj_lib_path}")



# 配置日志记录
def setup_logger():
    logger = logging.getLogger('SPHY_debug')
    logger.setLevel(logging.DEBUG)
    
    # 清除已有的处理器
    if logger.handlers:
        for handler in logger.handlers:
            handler.close()
        logger.handlers = []
    
    # 创建文件处理器
    log_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sphy_debug.log')
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.DEBUG)
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 设置日志格式
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加处理器到logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

# 初始化调试日志
logger = setup_logger()

# 将 time.clock() 替换为 time.perf_counter()
tic = time.perf_counter()

# 读取模型配置文件
config = configparser.RawConfigParser()

# 获取当前脚本所在目录的绝对路径
script_dir = os.path.dirname(os.path.abspath(__file__))

# 从命令行参数获取配置文件路径和输出目录
# 支持的命令行格式: python sphy.py [config_file_path] [output_dir]
config_path = None
custom_output_dir = None

if len(sys.argv) > 1:
    config_path = sys.argv[1]
    
    # 检查配置文件是否存在
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件未找到: {config_path}")
    
    # 如果提供了输出目录参数
    if len(sys.argv) > 2:
        custom_output_dir = sys.argv[2]
else:
    # 默认配置文件路径
    config_path = os.path.join(script_dir, 'sphy_config.cfg')
    
    # 检查默认配置文件是否存在
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件未找到: {config_path}")

# 使用 utf-8-sig 编码读取以处理 BOM 和特殊字符
with open(config_path, 'r', encoding='utf-8-sig') as f:
    config.read_file(f)

# 如果提供了自定义输出目录，更新配置文件中的输出目录设置
if custom_output_dir is not None:
    # 确保 OUTPUT 部分存在
    if not config.has_section('DIRS'):
        config.add_section('DIRS')
    # 设置自定义输出目录，确保以路径分隔符结尾
    p = custom_output_dir.replace('/', '\\')
    if not p.endswith('\\'):
        p += '\\'
    config.set('DIRS', 'outputdir', p)

# 验证 MODULES 部分是否存在
if not config.has_section('MODULES'):
    raise configparser.NoSectionError("MODULES", f"配置文件 {config_path} 中缺少 [MODULES] 部分")

# 关键修复：将 sphy 类定义移到实例化之前
class sphy(pcrm.DynamicModel):
	def __init__(self, config):
		# 打印模型信息
		print('The Spatial Processes in HYdrology (SPHY) model is')
		print('developed and owned by FutureWater, Wageningen, The Netherlands')
		print('Version 3.0, released June 2019')
		print(' ')
		
		#-缺失值定义
		self.MV= -9999
		# 初始化水量平衡变量用于单元格输出
		self.waterbalance = 0

		# 读取要使用的模块
		self.GlacFLAG = config.getint('MODULES','GlacFLAG')
		self.SnowFLAG = config.getint('MODULES','SnowFLAG')
		self.RoutFLAG = config.getint('MODULES','RoutFLAG')
		self.ResFLAG = config.getint('MODULES','ResFLAG')
		self.LakeFLAG = config.getint('MODULES','LakeFLAG')
		self.DynVegFLAG = config.getint('MODULES','DynVegFLAG')
		self.GroundFLAG = config.getint('MODULES','GroundFLAG')
		self.SedFLAG = config.getint('MODULES','SedFLAG')
		self.SedTransFLAG = config.getint('MODULES','SedTransFLAG')

		# 导入所需模块
		import datetime, calendar, ET, rootzone, subzone
		import utilities.reporting as reporting
		import utilities.timecalc as timecalc
		import utilities.netcdf2PCraster as netcdf2PCraster
		from math import pi
		#-标准python模块
		self.datetime = datetime
		self.calendar = calendar
		self.pi = pi
		#-FW自定义模块
		self.reporting = reporting
		self.timecalc = timecalc
		self.netcdf2PCraster = netcdf2PCraster
		self.ET = ET
		self.rootzone = rootzone
		self.subzone = subzone
		del datetime, calendar, pi, reporting, timecalc, ET, rootzone, subzone
		#-根据需要导入额外模块
		if self.GlacFLAG == 1:
			self.SnowFLAG = 1     #冰川模块启用时强制开启积雪模块
			self.GroundFLAG = 1		#冰川模块启用时强制开启地下水模块

		#-从配置文件读取输入和输出目录
		self.inpath = config.get('DIRS', 'inputdir')   #输入目录
		self.outpath = config.get('DIRS', 'outputdir')  #输出目录

		#-设置时间标准
		sy = config.getint('TIMING', 'startyear')
		sm = config.getint('TIMING', 'startmonth')
		sd = config.getint('TIMING', 'startday')
		ey = config.getint('TIMING', 'endyear')
		em = config.getint('TIMING', 'endmonth')
		ed = config.getint('TIMING', 'endday')
		self.startdate = self.datetime.datetime(sy,sm,sd)
		self.enddate = self.datetime.datetime(ey,em,ed)
		#-仅用于冰川退缩（在此处创建虚拟值以引入变量）
		self.dateAfterUpdate = self.startdate - self.datetime.timedelta(days=1)  #-only required for glacier retreat (create dummy value here to introduce the variable)

		#-为报告设置日期输入
		self.startYear = sy
		self.endYear = ey
		self.spinUpYears = config.getint('TIMING', 'spinupyears')
		self.simYears = self.endYear - self.startYear - self.spinUpYears + 1

		#-set the 2000 julian date number
		self.julian_date_2000 = 2451545
		#-read name of reporting table
		self.RepTab = config.get('REPORTING','RepTab')
		#-设置计算上游区域通量(mm)的选项
		self.mm_rep_FLAG = config.getint('REPORTING','mm_rep_FLAG')

		#-设置计算上游区域各分量通量(mm)的选项
		pars = ['Prec', 'ETa', 'GMelt', 'QSNOW', 'QROOTR', 'QROOTD', 'QRAIN', 'QGLAC', 'QBASE', 'QTOT', 'Seep']
		for i in pars:
			var = i + '_mm_FLAG'
			setattr(self, var, config.getint('REPORTING', var))

		#-设置计算水平衡时间序列的选项
		self.wbal_TSS_FLAG = config.getint('REPORTING','wbal_TSS_FLAG')

		#-setting clone map
		self.clonefile = self.inpath + config.get('GENERAL','mask')
		pcr.setclone(self.clonefile)
		self.clone = pcr.ifthen(pcr.readmap(self.clonefile), pcr.boolean(1))
		
		# 计算并输出单元格面积
		cellarea_map = pcr.cellarea()
		cellarea_value = pcr.cellvalue(cellarea_map, 1)[0]
		self.cellArea = cellarea_value
		print(f"单元格面积 (cellarea): {cellarea_value:.2f} 平方米")

		#-read general maps
		self.DEM = pcr.readmap(self.inpath + config.get('GENERAL','dem'))
		self.Slope = pcr.readmap(self.inpath + config.get('GENERAL','Slope'))
		self.Locations = pcr.readmap(self.inpath + config.get('GENERAL','locations'))

		#-读取土壤校准系数
		self.RootFieldFrac = config.getfloat('SOIL_CAL', 'RootFieldFrac') # 根区田间持水量系数
		self.RootSatFrac = config.getfloat('SOIL_CAL', 'RootSatFrac')  # 根区饱和含水量系数
		self.RootDryFrac = config.getfloat('SOIL_CAL', 'RootDryFrac')  # 根区干燥含水量系数
		self.RootWiltFrac = config.getfloat('SOIL_CAL', 'RootWiltFrac')  # 根区萎蔫含水量系数
		self.RootKsatFrac = config.getfloat('SOIL_CAL', 'RootKsatFrac')  # 根区饱和导水率系数

		#-read soil maps
		#-检查土壤转换函数标志
		self.PedotransferFLAG = config.getint('PEDOTRANSFER', 'PedotransferFLAG')
		#-如果使用土壤转换函数，则读取砂粒、黏粒、有机质和容重地图，否则直接读取土壤水力特性
		if self.PedotransferFLAG == 1:
			import utilities.pedotransfer
			self.pedotransfer = utilities.pedotransfer
			del utilities.pedotransfer

			#-初始化土壤转换函数过程
			self.pedotransfer.init(self, pcr, config, np)
		else:
			#self.Soil = pcr.readmap(self.inpath + config.get('SOIL','Soil'))
			self.RootFieldMap = pcr.readmap(self.inpath + config.get('SOIL','RootFieldMap')) * self.RootFieldFrac
			self.RootSatMap = pcr.readmap(self.inpath + config.get('SOIL','RootSatMap')) * self.RootSatFrac
			self.RootDryMap = pcr.readmap(self.inpath + config.get('SOIL','RootDryMap')) * self.RootDryFrac
			self.RootWiltMap = pcr.readmap(self.inpath + config.get('SOIL','RootWiltMap')) * self.RootWiltFrac
			self.RootKsat = pcr.readmap(self.inpath + config.get('SOIL','RootKsat')) * self.RootKsatFrac
			self.SubSatMap = pcr.readmap(self.inpath + config.get('SOIL','SubSatMap'))
			self.SubFieldMap = pcr.readmap(self.inpath + config.get('SOIL','SubFieldMap'))
			self.SubKsat = pcr.readmap(self.inpath + config.get('SOIL','SubKsat'))
			self.RootDrainVel = self.RootKsat * self.Slope

		# 读取并设置土壤参数，添加日志输出提示
		pars = ['CapRiseMax','RootDepthFlat','SubDepthFlat']
		for i in pars:
			try:
				setattr(self, i, pcr.readmap(self.inpath + config.get('SOILPARS',i)))
			except:
				setattr(self, i, config.getfloat('SOILPARS',i))
		
		# 地下水存储作为第三存储层，用于替代固定的底部通量
		if self.GroundFLAG == 1:
			import modules.groundwater 
			self.groundwater = modules.groundwater
			del modules.groundwater

			#-初始化地下水模块过程
			self.groundwater.init(self, pcr, config)

		else:
			# 如果不使用地下水模块，读取渗流和地下水位基准值
			self.SeepStatFLAG = config.getint('SOILPARS','SeepStatic')
			if self.SeepStatFLAG == 0: # set the seepage map series
				self.Seepmaps = self.inpath + config.get('SOILPARS', 'SeePage')
			else: #-为渗流设置静态地图或值
				try:
					self.SeePage = pcr.readmap(self.inpath + config.get('SOILPARS','SeePage'))
				except:
					self.SeePage = config.getfloat('SOILPARS','SeePage')
			try:
				self.GWL_base = pcr.readmap(self.inpath + config.get('SOILPARS','GWL_base'))
			except:
				self.GWL_base = config.getfloat('SOILPARS','GWL_base')

			self.SubDrainVel = self.SubKsat * self.Slope

		#-计算土壤特性
		self.RootField = self.RootFieldMap * self.RootDepthFlat  # 根区田间持水量
		self.RootSat = self.RootSatMap * self.RootDepthFlat   # 根区饱和含水量
		self.RootDry = self.RootDryMap * self.RootDepthFlat   # 根区干燥含水量
		self.RootWilt = self.RootWiltMap * self.RootDepthFlat	# 根区萎蔫含水量
		self.SubSat = self.SubSatMap * self.SubDepthFlat       # 地下饱和含水量
		self.SubField = self.SubFieldMap * self.SubDepthFlat   # 地下nfield持水量
		# 根区和亚表层传输时间
		self.RootTT = pcr.max((self.RootSat - self.RootField) / self.RootKsat, 0.0001)
		self.SubTT = pcr.max((self.SubSat - self.SubField) / self.SubKsat, 0.0001)
		# 如果不使用地下水模块，计算土壤最大和最小含水量用于地下水位缩放
		if self.GroundFLAG == 0:
			self.SoilMax = self.RootSat + self.SubSat
			self.SoilMin = self.RootDry + self.SubField

		#-read land use map
		self.LandUse = pcr.readmap(self.inpath + config.get('LANDUSE','LandUse'))

		#-Use the dynamic vegetation module
		if self.DynVegFLAG == 1:
			#-import dynamic vegetation module
			import modules.dynamic_veg
			self.dynamic_veg = modules.dynamic_veg
			del modules.dynamic_veg

			#-read init processes dynamic vegetation
			self.dynamic_veg.init(self, pcr, config)
		#-如果不使用动态植被模块，则读取作物系数表
		else:
			self.KcStatFLAG = config.getint('LANDUSE', 'KCstatic')
			if self.KcStatFLAG == 1:
				#-读取土地利用图和作物系数表
				self.kc_table = self.inpath + config.get('LANDUSE','CropFac')
				self.Kc = pcr.lookupscalar(self.kc_table, self.LandUse)
			else:
				#-设置作物系数地图序列
				self.Kcmaps = self.inpath + config.get('LANDUSE', 'KC')

		#-如果使用植物水分胁迫模块，读取p因子表
		self.PlantWaterStressFLAG = config.getint('PWS','PWS_FLAG')
		if self.PlantWaterStressFLAG == 1:
			PFactor = self.inpath + config.get('PWS', 'PFactor')
			self.PMap = pcr.lookupscalar(PFactor, self.LandUse)

		#-如果使用冰川模块，读取并设置冰川地图和参数
		if self.GlacFLAG:
			#-import glacier module
			import modules.glacier
			self.glacier = modules.glacier
			del modules.glacier

			#-初始化冰川模块过程
			self.glacier.init(self, pcr, config, pd, np, os)

		#-如果使用积雪模块，读取并设置积雪地图和参数
		if self.SnowFLAG == 1:
			#-import snow module
			import modules.snow
			self.snow = modules.snow
			del modules.snow
		
			#-read init processes glacier module
			self.snow.init(self, pcr, config)

		#-SCA双目标约束模块 (Snow Cover Area)
		try:
			self.SCA_FLAG = config.getint('SCA', 'SCA_FLAG')
		except Exception:
			self.SCA_FLAG = 0
		if self.SCA_FLAG:
			import modules.sca_objective
			self.sca_objective = modules.sca_objective
			del modules.sca_objective
			self.sca_objective.init(self, pcr, config)

		#-读取和设置气候强迫数据以及参考蒸散量计算

		#-读取降水数据
		#-读取netcdf格式降水强迫标志
		self.precNetcdfFLAG = config.getint('CLIMATE', 'precNetcdfFLAG')
		if self.precNetcdfFLAG == 1:
			#-读取netcdf格式强迫的配置
			self.netcdf2PCraster.getConfigNetcdf(self, config, 'Prec', 'CLIMATE')

			 #-确定netcdf文件和模型域的x,y坐标以及对应模型域的netcdf索引
			self.netcdf2PCraster.netcdf2pcrInit(self, pcr, 'Prec')
		else:
			#-读取降水强迫文件夹
			self.Prec = self.inpath + config.get('CLIMATE','Prec')


		#-读取降水数据
		#-读取netcdf格式温度强迫标志
		self.tempNetcdfFLAG = config.getint('CLIMATE', 'tempNetcdfFLAG')
		if self.tempNetcdfFLAG == 1:
			#-读取netcdf格式强迫的配置
			self.netcdf2PCraster.getConfigNetcdf(self, config, 'Temp', 'CLIMATE')

			#-确定netcdf文件和模型域的x,y坐标以及对应模型域的netcdf索引
			self.netcdf2PCraster.netcdf2pcrInit(self, pcr, 'Temp')
		else:
			#-读取温度强迫文件夹
			self.Tair = self.inpath + config.get('CLIMATE','Tair')
		#-读取温度校正因子（标量，向后兼容）
		try:
			self.Tcorr = config.getfloat("CLIMATE", "Tcorr_fact")
		except:
			self.Tcorr = 0.0
		#-读取逐月温度校正模式（12个逗号分隔的归一化值，年均=1.0）
		try:
			tcorr_str = config.get("CLIMATE", "Tcorr_monthly")
			self.Tcorr_monthly = [float(x.strip()) for x in tcorr_str.split(",")]
			if len(self.Tcorr_monthly) != 12:
				self.Tcorr_monthly = None
		except:
			self.Tcorr_monthly = None
		#-read monthly DDFS (12 comma-separated values, overrides single DDFS)
		try:
			ddfs_str = config.get("SNOW", "ddfs_monthly")
			self.DDFS_monthly = [float(x.strip()) for x in ddfs_str.split(",")]
			if len(self.DDFS_monthly) != 12:
				self.DDFS_monthly = None
		except:
			self.DDFS_monthly = None
		#-读取温度校正缩放因子（仅对逐月模式有效）
		try:
			self.Tcorr_scale = config.getfloat("CLIMATE", "Tcorr_scale")
		except:
			self.Tcorr_scale = 1.0
		#-读取Tmin校正比例 (0=Tmax only, 1=uniform)
		try:
			self.Tcorr_tmin_frac = config.getfloat("CLIMATE", "Tcorr_tmin_frac")
		except:
			self.Tcorr_tmin_frac = 1.0
		#-读取降水校正因子
		try:
			self.Pcorr_fact = config.getfloat("CLIMATE", "Pcorr_fact")
		except:
			self.Pcorr_fact = 1.0
		#-读取参考蒸散量时间序列输入标志
		self.ETREF_FLAG = config.getint('ETREF','ETREF_FLAG')
		#-确定使用给定的参考蒸散量时间序列还是使用Hargreaves方法计算
		if self.ETREF_FLAG == 1:
			self.ETref = self.inpath + config.get('ETREF','ETref')
		else:
			self.Lat = pcr.readmap(self.inpath + config.get('ETREF','Lat'))
			#-读取netcdf格式最低温度强迫标志
			self.TminNetcdfFLAG = config.getint('ETREF', 'TminNetcdfFLAG')
			if self.TminNetcdfFLAG == 1:
				#-读取netcdf格式强迫的配置
				self.netcdf2PCraster.getConfigNetcdf(self, config, 'Tmin', 'ETREF')

				#-确定netcdf文件和模型域的x,y坐标以及对应模型域的netcdf索引
				self.netcdf2PCraster.netcdf2pcrInit(self, pcr, 'Tmin')
			else:
				self.Tmin = self.inpath + config.get('ETREF','Tmin')
			 #-读取netcdf格式最高温度强迫标志
			self.TmaxNetcdfFLAG = config.getint('ETREF', 'TmaxNetcdfFLAG')
			if self.TmaxNetcdfFLAG == 1:
				#-读取netcdf格式强迫的配置
				self.netcdf2PCraster.getConfigNetcdf(self, config, 'Tmax', 'ETREF')

				#-确定netcdf文件和模型域的x,y坐标以及对应模型域的netcdf索引
				self.netcdf2PCraster.netcdf2pcrInit(self, pcr, 'Tmax')
			else:
				self.Tmax = self.inpath + config.get('ETREF','Tmax')
			self.Gsc = config.getfloat('ETREF', 'Gsc')  # 太阳常数
			import hargreaves
			self.Hargreaves = hargreaves
			del hargreaves

		#-读取反照率数据（来自GLACIER部分）
		self.AlbedoNetcdfFLAG = config.getint('GLACIER', 'alphaNetcdfFLAG')
		if self.AlbedoNetcdfFLAG == 1:
			self.netcdf2PCraster.getConfigNetcdf(self, config, 'Alpha', 'GLACIER')
			self.netcdf2PCraster.netcdf2pcrInit(self, pcr, 'Alpha')
		else:
			self.Albedo = self.inpath + config.get('GLACIER', 'Alpha')

		#-读取短波辐射数据
		self.SWNetcdfFLAG = config.getint('CLIMATE', 'swNetcdfFLAG')
		if self.SWNetcdfFLAG == 1:
			self.netcdf2PCraster.getConfigNetcdf(self, config, 'SW', 'CLIMATE')
			self.netcdf2PCraster.netcdf2pcrInit(self, pcr, 'SW')
		else:
			self.SW = self.inpath + config.get('CLIMATE', 'SW')
			
		#-读取和设置路由地图和参数
		if self.RoutFLAG == 1:
			import modules.routing 
			self.routing = modules.routing
			del modules.routing
			
			#-初始化路由模块过程
			self.routing.init(self, pcr, config)

		#-读取和设置路由地图和参数
		if self.ResFLAG == 1 or self.LakeFLAG == 1:
			#-导入高级路由模块
			import modules.advanced_routing
			self.advanced_routing = modules.advanced_routing
			del modules.advanced_routing
			
			#-初始化高级路由模块过程
			self.advanced_routing.init(self, pcr, config)

		 #-如果使用湖泊模块，读取湖泊地图和参数
		if self.LakeFLAG == 1:
			#-import lakes module
			import modules.lakes
			self.lakes = modules.lakes
			del modules.lakes

			#-初始化湖泊模块过程
			self.lakes.init(self, pcr, config)

		#-如果使用水库模块，读取水库地图和参数
		if self.ResFLAG == 1:
			#-import reservoirs module
			import modules.reservoirs
			self.reservoirs = modules.reservoirs
			del modules.reservoirs

			#-read init processes reservoirs
			self.reservoirs.init(self, pcr, config)

		#-读取水库蒸散量计算标志
		self.ETOpenWaterFLAG = config.getint('OPENWATER', 'ETOpenWaterFLAG')
		if self.ETOpenWaterFLAG == 1:
			#-读取开放水域作物系数
			self.kcOpenWater = config.getfloat('OPENWATER', 'kcOpenWater')
			#-读取开放水域分数图
			self.openWaterFrac = pcr.readmap(self.inpath + config.get('OPENWATER', 'openWaterFrac'))
			#-确定开放水域地图，在开放水域范围内每个水库/湖泊的值
			self.openWater = pcr.ifthenelse(self.openWaterFrac > 0, pcr.scalar(1), pcr.scalar(0))
			self.openWaterNominal = pcr.clump(pcr.nominal(self.openWater))
			self.openWaterNominal = pcr.nominal(pcr.areamaximum(pcr.scalar(self.ResID), self.openWaterNominal))
		else:
			#-将开放水域分数图的所有单元格设置为0
			self.openWaterFrac = self.DEM * 0
			self.openWater = 0
			self.ETOpenWater = 0

		#-读取入渗超量的地图和参数
		self.InfilFLAG = config.getfloat('INFILTRATION', 'Infil_excess')
		if self.InfilFLAG == 1:
			self.K_eff = config.getfloat('INFILTRATION', 'K_eff')  # 有效导水率
			try:
				self.Alpha = config.getfloat('INFILTRATION', 'Alpha')  # 经验参数
			except:
				self.Alpha = pcr.readmap(self.inpath + config.get('INFILTRATION', 'Alpha'))
			try:
				self.Labda_Infil = config.getfloat('INFILTRATION', 'Labda_infil')  # 坡度因子
			except:
				self.Labda_Infil = pcr.readmap(self.inpath + config.get('INFILTRATION', 'Labda_infil'))
			try:
				self.paved_table = self.inpath + config.get('INFILTRATION','PavedFrac')  # 不透水面积分数表
				self.pavedFrac = pcr.lookupscalar(self.paved_table, self.LandUse)
			except:
				self.pavedFrac = 0

		#-读取土壤侵蚀的地图和参数
		if self.SedFLAG == 1:
			#-读取土壤侵蚀模型选择器（1为MUSLE，2为MMF）
			self.SedModel = config.getfloat('SEDIMENT', 'SedModel')

			#-读取岩石分数图
			self.RockFrac = pcr.readmap(self.inpath + config.get('SEDIMENT', 'RockFrac'))

			#-read MUSLE input parameters
			if self.SedModel == 1:
				#-import musle module
				import modules.musle
				self.musle = modules.musle
				del modules.musle

				#-read init processes musle
				self.musle.init(self, pcr, config)

			#-read MMF input parameters
			if self.SedModel == 2:
				#-import mmf module
				import modules.mmf
				self.mmf = modules.mmf
				del modules.mmf

				#-read init processes mmf
				self.mmf.init(self, pcr, config)

			#-read input parameters for sediment transport
			if self.SedTransFLAG == 1:
				#-import sediment transport module
				import modules.sediment_transport
				self.sediment_transport = modules.sediment_transport
				del modules.sediment_transport

				#-read init processes sediment transport
				self.sediment_transport.init(self, pcr, config, csv, np)

		#-设置弧度全局选项
		pcr.setglobaloption('radians')

	#-initial section
	def initial(self):
		#-timer
		self.counter = 0
		#-initial date
		self.curdate = self.startdate

		#-初始土壤特性
        #-初始根区含水量
		if not config.get('SOIL_INIT','RootWater'):
			self.RootWater = self.RootField
		else:
			try:
				self.RootWater = config.getfloat('SOIL_INIT','RootWater')
			except:
				self.RootWater = pcr.readmap(self.inpath + config.get('SOIL_INIT','RootWater'))
		#-初始亚表层含水量
		if not config.get('SOIL_INIT','SubWater'):
			self.SubWater = self.SubField
		else:
			try:
				self.SubWater = config.getfloat('SOIL_INIT','SubWater')
			except:
				self.SubWater = pcr.readmap(self.inpath + config.get('SOIL_INIT','SubWater'))
		#-初始根区+亚表层含水量
		self.SoilWater = self.RootWater + self.SubWater
		#-初始毛管上升
		try:
			self.CapRise = config.getfloat('SOIL_INIT','CapRise')
		except:
			self.CapRise = pcr.readmap(self.inpath + config.get('SOIL_INIT','CapRise'))
		#-初始根区排水
		try:
			self.RootDrain = config.getfloat('SOIL_INIT','RootDrain')
		except:
			self.RootDrain = pcr.readmap(self.inpath + config.get('SOIL_INIT','RootDrain'))

		if self.DynVegFLAG == 1:
			#-read initial conditions dynamic vegetation
			self.dynamic_veg.initial(self, pcr)

		elif self.KcStatFLAG == 0:
			#-set initial kc value to one, if kc map is not available for first timestep
			self.KcOld = pcr.scalar(1)

		#-initial groundwater properties
		if self.GroundFLAG == 1:
			#-read initial conditions groundwater module
			self.groundwater.initial(self, pcr, config)
		else:
			#-initial drainage from subsoil
			try:
				self.SubDrain = config.getfloat('SOIL_INIT','SubDrain')
			except:
				self.SubDrain = pcr.readmap(self.inpath + config.get('SOIL_INIT','SubDrain'))
			#-initial seepage value if seepage map series is used
			if self.SeepStatFLAG == 0:
				self.SeepOld = pcr.scalar(0)

		#-initial snow properties
		if self.SnowFLAG:
			#-read initial conditions snow module
			self.snow.initial(self, pcr, config)
		else:
			self.SnowStore = pcr.scalar(0)

		#-initial glacier properties
		if self.GlacFLAG:
			#-read initial conditions glacier
			self.glacier.initial(self, pcr, pd)
		else:
			self.GlacFrac = pcr.scalar(0)

		#-initial routed total runoff and of individual components
		if self.RoutFLAG == 1:
			#-read init processes routing
			self.routing.initial(self, pcr, config)

		#-initial storage in lakes and reservoirs
		if self.LakeFLAG == 1 or self.ResFLAG == 1:
			#-Read initial storages from table/reservoir file
			if self.LakeFLAG == 1:
				#-read initial conditions lakes
				self.lakes.initial(self, pcr, config)
			if self.ResFLAG == 1:
				#-read initial conditions reservoirs
				self.reservoirs.initial(self, pcr, config)

			#-read init processes advanced routing
			self.advanced_routing.initial(self, pcr, config)

		#-Initial routed volume of sediment
		if self.SedFLAG == 1 and self.SedTransFLAG == 1:
			#-read init processes sediment transport
			self.sediment_transport.initial(self, pcr, config)

		#-Initial values for reporting and setting of time-series
		#-set time-series reporting for mm flux from upstream area for prec and eta
		pars = ['Prec','ETa','GMelt','QSNOW','QROOTR','QROOTD','QRAIN','QGLAC','QBASE','QTOT','Seep']
		for i in pars:
			if self.mm_rep_FLAG == 1 and eval('self.' + i + '_mm_FLAG'):
				setattr(self, i + 'SubBasinTSS', pcrm.TimeoutputTimeseries(i + 'SubBasinTSS', self, self.Locations, noHeader=False))

		#-WATER BALANCE
		self.oldRootWater = self.RootWater
		self.oldSubWater = self.SubWater
		if self.GroundFLAG:
			self.oldGw = self.Gw
		if self.wbal_TSS_FLAG:
			self.wbalTSS = pcrm.TimeoutputTimeseries("wbalTSS", self, self.Locations, noHeader=True)
			self.wbalTotTSS = pcrm.TimeoutputTimeseries("wbalTotTSS", self, self.Locations, noHeader=True)
		self.waterbalanceTot = pcr.scalar(0.)

		#-read reporting options from csv file
		self.reporting.initial(self, pcr, csv, pcrm)
		
		#-set reporting of water balances for lakes
		if self.LakeFLAG == 1 and config.getint('REPORTING', 'Lake_wbal') ==1:
			#-read initial conditions reporting lakes
			self.lakes.initial_reporting(self, pcr, pcrm)
		#-set reporting of water balances for reservoirs
		if self.ResFLAG == 1 and config.getint('REPORTING', 'Res_wbal') == 1:
			#-read initial conditions reporting reservoirs
			self.reservoirs.initial_reporting(self, pcr, pcrm)

	def dynamic(self):
		self.counter+=1
		print(str(self.curdate.day)+'-'+str(self.curdate.month)+'-'+str(self.curdate.year)+'  t = '+str(self.counter))
		
		# 获取适合当前环境的索引基数，与view_output.py保持一致
		def get_pcraster_index():
			try:
				# 创建一个简单的测试地图
				test_map = pcr.ones()
				# 尝试索引1（Windows环境通常使用1）
				pcr.cellvalue(test_map, 1)
				return 1
			except:
				# 如果索引1失败，尝试索引0
				try:
					pcr.cellvalue(test_map, 0)
					return 0
				except:
					# 如果都失败，返回默认值1
					return 1
	
		best_idx = get_pcraster_index()
		
		#-Snow and rain fraction settings for non-glacier part of model cell
		SnowFrac = pcr.ifthenelse(self.SnowStore > 0, pcr.scalar(1 - self.GlacFrac), 0)
		RainFrac = pcr.ifthenelse(self.SnowStore == 0, pcr.scalar(1 - self.GlacFrac), 0)

		#-read the precipitation correction factor (scalar or map)
		try:
			self.Pcorr_fact = config.getfloat("CLIMATE", "Pcorr_fact")
		except:
			try:
				self.Pcorr_fact = pcr.readmap(
					self.inpath + config.get("CLIMATE", "Pcorr_fact")
				)
			except:
				self.Pcorr_fact = 1.0

		#-Read the precipitation time-series
		Precip = None
		try:
			if self.precNetcdfFLAG == 1:
				#-验证 NetCDF 文件路径
				try:
					prec_netcdf_path = config.get('CLIMATE', 'precNetcdf')
					if os.path.exists(prec_netcdf_path):
						logger.debug(f"降水 NetCDF 文件存在: {prec_netcdf_path}")
					else:
						logger.error(f"降水 NetCDF 文件不存在: {prec_netcdf_path}")
						Precip = pcr.ifthen(self.clone, pcr.scalar(0))
						raise Exception("NetCDF 文件不存在")
				except Exception as e:
					logger.error(f"获取 NetCDF 文件路径出错: {str(e)}")
					Precip = pcr.ifthen(self.clone, pcr.scalar(0))
					raise

				#-跳过 NetCDF 文件内容检查，直接读取数据
				logger.debug("跳过 NetCDF 文件内容检查，直接读取数据")

				#-read forcing by netcdf input
				logger.debug(f"正在读取降水数据，时间步: {self.counter}")
				Precip = self.netcdf2PCraster.netcdf2pcrDynamic(self, pcr, 'Prec') / self.Pcorr_fact
				logger.debug("降水数据读取成功")
			else:
				#-read forcing by map input
				Precip = pcr.readmap(pcrm.generateNameT(self.Prec, self.counter)) / self.Pcorr_fact
		except Exception as e:
			logger.error(f"读取降水数据出错: {str(e)}")
			Precip = pcr.ifthen(self.clone, pcr.scalar(0))

		Precip_np = pcr.pcr2numpy(Precip, -9999)
		Precip_valid = Precip_np[Precip_np != -9999]

		PrecipTot = Precip
		
		#-Report Precip
		self.reporting.reporting(self, pcr, 'TotPrec', Precip)
		self.reporting.reporting(self, pcr, 'TotPrecF', Precip * (1-self.GlacFrac))
		
		#-Temperature and determine reference evapotranspiration
		Temp = None
		try:
			if self.tempNetcdfFLAG == 1:
				#-read forcing by netcdf input
				Temp = self.netcdf2PCraster.netcdf2pcrDynamic(self, pcr, 'Temp')
			else:
				#-read forcing by map input
				Temp = pcr.readmap(pcrm.generateNameT(self.Tair, self.counter))
		except Exception as e:
			logger.error(f"读取温度数据出错: {str(e)}")
			Temp = pcr.scalar(15)

		#-Apply temperature correction (monthly-varying if configured)
		if self.Tcorr_monthly is not None:
			month_idx = self.curdate.month - 1
			Tcorr_eff = self.Tcorr_monthly[month_idx] * self.Tcorr_scale
		else:
			Tcorr_eff = self.Tcorr
		Temp = Temp + Tcorr_eff

		Temp_np = pcr.pcr2numpy(Temp, -9999)
		Temp_valid = Temp_np[Temp_np != -9999]

		#-Read TempMin and TempMax (always needed for snow module sinusoidal melt)
		if self.TminNetcdfFLAG == 1:
			#-read forcing by netcdf input
			TempMin = self.netcdf2PCraster.netcdf2pcrDynamic(self, pcr, 'Tmin')
		else:
			#-read forcing by map input
			TempMin = pcr.readmap(pcrm.generateNameT(self.Tmin, self.counter))
		TempMin = TempMin + Tcorr_eff * self.Tcorr_tmin_frac
		if self.TmaxNetcdfFLAG == 1:
			#-read forcing by netcdf input
			TempMax = self.netcdf2PCraster.netcdf2pcrDynamic(self, pcr, 'Tmax')
		else:
			#-read forcing by map input
			TempMax = pcr.readmap(pcrm.generateNameT(self.Tmax, self.counter))
		TempMax = TempMax + Tcorr_eff
		if self.ETREF_FLAG == 0:
			ETref = self.Hargreaves.Hargreaves(pcr, self.Hargreaves.extrarad(self, pcr), Temp, TempMax, TempMin)
		else:
			ETref = pcr.readmap(pcrm.generateNameT(self.ETref, self.counter))
		#-Report ETref
		self.reporting.reporting(self, pcr, 'TotETref', ETref)
		self.reporting.reporting(self, pcr, 'TotETrefF', ETref * (1-self.GlacFrac))
		
		#-Interception and effective precipitation
		if self.DynVegFLAG == 1:
			#-read dynamic processes dynamic vegetation
			Precip = self.dynamic_veg.dynamic(self, pcr, pcrm, np, Precip, ETref)

		elif self.KcStatFLAG == 0:
			#-Try to read the KC map series
			try:
				self.Kc = pcr.readmap(pcrm.generateNameT(self.Kcmaps, self.counter))
				self.KcOld = self.Kc
			except:
				self.Kc = self.KcOld
		#-report mm effective precipitation for sub-basin averages
		if self.mm_rep_FLAG == 1 and self.Prec_mm_FLAG == 1 and (self.RoutFLAG == 1 or self.ResFLAG == 1 or self.LakeFLAG == 1):
			self.PrecSubBasinTSS.sample(pcr.catchmenttotal(Precip * (1-self.GlacFrac), self.FlowDir) / pcr.catchmenttotal(1, self.FlowDir))

		#-Read radiation data for glacier module
		Alpha = None
		SW = None
		CloudFactor = None
		try:
			# 动态读取反照率时间序列 (YYYYMMDD格式)
			if self.AlbedoNetcdfFLAG == 1:
				Alpha = self.netcdf2PCraster.netcdf2pcrDynamic(self, pcr, 'Alpha')
			else:
				albedo_date = self.curdate.strftime('%Y%m%d')
				Alpha = pcr.readmap(self.Albedo + '/' + albedo_date + '.map')

			# 动态读取短波辐射时间序列 (YYYYMMDD格式)
			if self.SWNetcdfFLAG == 1:
				SW = self.netcdf2PCraster.netcdf2pcrDynamic(self, pcr, 'SW')
			else:
				sw_date = self.curdate.strftime('%Y%m%d')
				SW = pcr.readmap(self.SW + '/' + sw_date + '.map')

			SW_np = pcr.pcr2numpy(SW, -9999)
			SW_valid = SW_np[SW_np != -9999]

			# 云因子暂时设为1（后续可以通过类似方式读取动态数据）
			CloudFactor = pcr.ifthen(self.clone, pcr.scalar(1.0))
		except Exception as e:
			logger.warning(f"读取辐射数据出错: {str(e)}")
			# 使用默认值
			Alpha = pcr.ifthen(self.clone, pcr.scalar(0.32))
			SW = pcr.ifthen(self.clone, pcr.scalar(0))
			CloudFactor = pcr.ifthen(self.clone, pcr.scalar(1.0))

		#-Snow, rain, and glacier calculations for glacier fraction of cell
		if self.GlacFLAG:
			#-read dynamic processes glacier
			Rain_GLAC, Snow_GLAC, ActSnowMelt_GLAC, SnowR_GLAC, GlacMelt, GlacPerc, self.GlacR = self.glacier.dynamic(self, pcr, pd, Temp, Precip, Alpha, SW, CloudFactor)
		#-If glacier module is not used, then
		else:
			Rain_GLAC = 0
			Snow_GLAC = 0
			ActSnowMelt_GLAC = 0
			self.TotalSnowStore_GLAC = 0
			SnowR_GLAC = 0
			self.GlacR = 0
			GlacMelt = 0
			GlacPerc = 0

		# Calculate snow and rain for non-glacier part of cell
		if self.SnowFLAG == 1:
			#-read dynamic processes snow
			#-apply monthly DDFS if configured
			if self.DDFS_monthly is not None:
				self.snow.DDFS = self.DDFS_monthly[month_idx]
			Rain, self.SnowR, self.SnowSoil, OldTotalSnowStore = self.snow.dynamic(self, pcr, Temp, TempMin, TempMax, Precip, Snow_GLAC, ActSnowMelt_GLAC, SnowFrac, RainFrac, SnowR_GLAC)
		else:
			Rain = Precip
			self.SnowR = 0
			self.SnowSoil = 0
			OldTotalSnowStore = 0
			self.TotalSnowStore = 0
		#-SCA tracking: record daily snow cover by elevation band
		if self.SCA_FLAG:
			self.sca_objective.daily(self, pcr)
		#-Report Rain
		self.reporting.reporting(self, pcr, 'TotRain', Rain)
		self.reporting.reporting(self, pcr, 'TotRainF', Rain * (1-self.GlacFrac) + Rain_GLAC)  # for entire cell
		
		#-Potential evapotranspiration
		ETpot = self.ET.ETpot(ETref, self.Kc)
		if self.ETOpenWaterFLAG == 1:
			self.ETOpenWater = self.ET.ETpot(ETref, self.kcOpenWater)
		#-Report ETpot
		self.reporting.reporting(self, pcr, 'TotETpot', ETpot)
		self.reporting.reporting(self, pcr, 'TotETpotF', ETpot * RainFrac)
		
		#-Rootzone calculations
		self.RootWater = self.RootWater + self.CapRise + self.SnowSoil
		#-Calculate rootzone runoff
		tempvar = self.rootzone.RootRunoff(self, pcr, RainFrac, Rain)
		#-Rootzone runoff
		RootRunoff = tempvar[0]
		#-Infiltration
		Infil = tempvar[1]
		#-Report infiltration
		self.reporting.reporting(self, pcr, 'Infil', Infil)
	    #-Updated rootwater content
		self.RootWater = pcr.ifthenelse(RainFrac > 0, self.RootWater + Infil, self.RootWater)
		
		#-Actual evapotranspiration
		if self.PlantWaterStressFLAG == 1:
			etreddry = self.ET.ks(self, pcr, ETpot)
		else:
			etreddry = pcr.max(pcr.min((self.RootWater - self.RootDry) / (self.RootWilt - self.RootDry), 1), 0)
		self.reporting.reporting(self, pcr, 'PlantStress', 1 - etreddry)
		ETact = self.ET.ETact(pcr, ETpot, self.RootWater, self.RootSat, etreddry, RainFrac)
		#-Report the actual evapotranspiration
		self.reporting.reporting(self, pcr, 'TotETact', ETact * (1-self.openWaterFrac) + self.ETOpenWater * self.openWaterFrac)
		#-Actual evapotranspiration, corrected for rain fraction
		ActETact = ETact * RainFrac
		#-Report the actual evapotranspiration, corrected for rain fraction
		self.reporting.reporting(self, pcr, 'TotETactF', ActETact)
		if self.mm_rep_FLAG == 1 and self.ETa_mm_FLAG == 1 and (self.RoutFLAG == 1 or self.ResFLAG == 1 or self.LakeFLAG == 1):
			self.ETaSubBasinTSS.sample(pcr.catchmenttotal(ActETact, self.FlowDir) / pcr.catchmenttotal(1, self.FlowDir))
		#-Update rootwater content
		self.RootWater = pcr.max(self.RootWater - ETact, 0)
		
		#-Calculate drainage
		temp_RootDrain = self.rootzone.RootDrainage(pcr, self.RootWater, self.RootDrain, self.RootField, self.RootSat, self.RootDrainVel, self.RootTT)
		#-Calculate percolation
		temp_rootperc = self.rootzone.RootPercolation(pcr, self.RootWater, self.SubWater, self.RootField, self.RootTT, self.SubSat)
		#-Total sum of water able to leave the soil
		RootOut = temp_RootDrain + temp_rootperc
		#-Calculate new values for drainage and percolation (to be used when RootOut > RootExcess)
		newdrain, newperc = self.rootzone.CalcFrac(pcr, self.RootWater, self.RootField, temp_RootDrain, temp_rootperc)
		#-Determine whether the new values need to be used
		rootexcess = pcr.max(self.RootWater - self.RootField, 0)
		self.RootDrain = pcr.ifthenelse(RootOut > rootexcess, newdrain, temp_RootDrain)
		rootperc = pcr.ifthenelse(RootOut > rootexcess, newperc, temp_rootperc)
		#-Update the RootWater content
		# Roottemp = self.RootWater
		self.RootWater = self.RootWater - (self.RootDrain + rootperc)
		
		#-Report rootzone percolation, corrected for fraction
		self.reporting.reporting(self, pcr, 'TotRootPF', rootperc * (1 - self.GlacFrac))
		#-Report rootwater content
		self.reporting.reporting(self, pcr, 'StorRootW', self.RootWater * (1-self.openWaterFrac))

		#-Sub soil calculations
		self.SubWater = self.SubWater + rootperc
		if self.GroundFLAG == 0:
			if self.SeepStatFLAG == 0:
				try:
					self.SeePage = pcr.readmap(pcrm.generateNameT(self.Seepmaps, self.counter))
					self.SeepOld = self.SeePage
				except:
					self.SeePage = self.SeepOld

			#-Report seepage
			self.reporting.reporting(self, pcr, 'TotSeepF', pcr.scalar(self.SeePage))
			self.SubWater = pcr.min(pcr.max(self.SubWater - self.SeePage, 0), self.SubSat)
			if self.mm_rep_FLAG == 1 and self.Seep_mm_FLAG == 1 and (self.RoutFLAG == 1 or self.ResFLAG == 1 or self.LakeFLAG == 1):
				self.SeepSubBasinTSS.sample(pcr.catchmenttotal(self.SeePage, self.FlowDir) / pcr.catchmenttotal(1, self.FlowDir))
		#-Capillary rise
		self.CapRise = self.subzone.CapilRise(pcr, self.SubField, self.SubWater, self.CapRiseMax, self.RootWater, self.RootSat, self.RootField)
		#-Report capillary rise, corrected for fraction
		self.reporting.reporting(self, pcr, 'TotCapRF', self.CapRise * (1-self.GlacFrac))
		#-Update sub soil water content
		self.SubWater = self.SubWater - self.CapRise
		
		if self.GroundFLAG == 1:   # sub percolation will be calculated instead of subdrainage
			subperc = self.subzone.SubPercolation(pcr, self.SubWater, self.SubField, self.SubTT, self.Gw, self.GwSat)
			ActSubPerc = subperc * (1-self.GlacFrac)
			#-Report the subzone percolation, corrected for the fraction
			self.reporting.reporting(self, pcr, 'TotSubPF', ActSubPerc)
			#-Update sub soil water content
			self.SubWater = self.SubWater - subperc
		else: # sub drainage will be calculated instead of sub percolation
			self.SubDrain = self.subzone.SubDrainage(pcr, self.SubWater, self.SubField, self.SubSat, self.SubDrainVel, self.SubDrain, self.SubTT)
			#-Report drainage from subzone
			self.reporting.reporting(self, pcr, 'TotSubDF', self.SubDrain)
			#-Update sub soil water content
			self.SubWater = self.SubWater - self.SubDrain
		#-Report rootwater content
		self.reporting.reporting(self, pcr, 'StorSubW', self.SubWater * (1-self.openWaterFrac))
		
		#-Changes in soil water storage
		OldSoilWater = self.SoilWater
		self.SoilWater = (self.RootWater + self.SubWater) * (1-self.GlacFrac)

		#-Rootzone runoff
		self.RootRR = RootRunoff * RainFrac * (1-self.openWaterFrac)
		#-Report rootzone runoff, corrected for fraction
		self.reporting.reporting(self, pcr, 'TotRootRF', self.RootRR)
		#-Rootzone drainage
		self.RootDR = self.RootDrain * (1-self.GlacFrac) * (1-self.openWaterFrac)
		#-Report rootzone drainage, corrected for fraction
		self.reporting.reporting(self, pcr, 'TotRootDF', self.RootDR)
		#-Rain runoff
		self.RainR = self.RootRR + self.RootDR
		#-Report rain runoff
		self.reporting.reporting(self, pcr, 'TotRainRF', self.RainR)

		#-Groundwater calculations
		if self.GroundFLAG == 1:
			#-读取地下水模块动态过程
			self.groundwater.dynamic(self, pcr, ActSubPerc, GlacPerc)
		else:
			#-Use drainage from subsoil as baseflow
			self.BaseR = self.SubDrain
			#-Groundwater level as scaled between min and max measured gwl
			SoilAct = self.RootWater + self.SubWater
			SoilRel = (SoilAct - self.SoilMin) / (self.SoilMax - self.SoilMin) # scale between 0 (dry) and 1 (wet)
			GWL = self.GWL_base - (SoilRel-0.5) * self.GWL_base
			#-Report groundwater
			self.reporting.reporting(self, pcr, 'GWL', GWL)
		
		#-Report Total runoff
		TotR = self.BaseR + self.RainR + self.SnowR + self.GlacR



		#-Report Total runoff
		self.reporting.reporting(self, pcr, 'TotRF', TotR)
		
		#-Routing for lake and/or reservoir modules
		if self.LakeFLAG == 1 or self.ResFLAG == 1:
			#-读取高级路由动态过程
			Q = self.advanced_routing.dynamic(self, pcr, pcrm, config, TotR, self.ETOpenWater, PrecipTot)

		#-常规路由模块
		elif self.RoutFLAG == 1:
			try:
				self.routing.dynamic(self, pcr, TotR)
			except Exception as e:
				logger.error(f"汇流模块调用失败: {str(e)}")
			
			if self.GlacFLAG:
				#-读取冰川动态报告过程
				self.glacier.dynamic_reporting(self, pcr, pd, np)

		#-水量平衡
		if self.GlacFLAG and self.GlacRetreat == 1:
			GlacTable_MODid = self.GlacTable.loc[:,['FRAC_GLAC', 'ICE_DEPTH']]
			GlacTable_MODid['ICE_DEPTH'] = GlacTable_MODid['ICE_DEPTH'] * GlacTable_MODid['FRAC_GLAC']
			GlacTable_MODid = GlacTable_MODid.groupby(GlacTable_MODid.index).sum()
			GlacTable_MODid.fillna(0., inplace=True)
			#-报告冰川厚度的PCRaster地图
			iceDepth = np.zeros(self.ModelID_1d.shape)
			# 优化：创建向量化映射
			glac_mod_ids = self.GlacTable.index.values
			glac_keys = np.array(self.GlacierKeys)
			modid_to_modid_idx = {mod_id: idx for idx, mod_id in enumerate(GlacTable_MODid.index)}
			modid_idx_for_keys = np.array([modid_to_modid_idx.get(mod_id, -1) for mod_id in glac_mod_ids])
			valid_mask = modid_idx_for_keys >= 0
			valid_keys = glac_keys[valid_mask]
			valid_modid_indices = modid_idx_for_keys[valid_mask]
			iceDepth[valid_keys] = GlacTable_MODid['ICE_DEPTH'].values[valid_modid_indices]
			iceDepth = iceDepth.reshape(self.ModelID.shape)
			iceDepth = pcr.numpy2pcr(pcr.Scalar, iceDepth, self.MV)
			iceDepth = pcr.ifthen(self.clone, iceDepth)  #-仅在克隆区域为True时使用值
			iceDepth = iceDepth * 1000 # in mm
			#-存储变化量
			dS = ((self.RootWater - self.oldRootWater) + (self.SubWater - self.oldSubWater)) * (1-self.GlacFrac) + (self.Gw - self.oldGw) + \
				(self.TotalSnowStore-OldTotalSnowStore) + (iceDepth - self.oldIceDepth)
			#-设置冰川的旧状态变量
			self.oldIceDepth = iceDepth; iceDepth = None; del iceDepth;
			GlacTable_MODid = None; del GlacTable_MODid;
		elif self.GroundFLAG:
			#-存储变化量
			dS = ((self.RootWater - self.oldRootWater) + (self.SubWater - self.oldSubWater)) * (1-self.GlacFrac) + (self.Gw - self.oldGw) + \
				(self.TotalSnowStore-OldTotalSnowStore)
			# 设置地下水的旧状态变量
			self.oldGw = self.Gw
		else:
			#-存储变化量
			dS = ((self.RootWater - self.oldRootWater) + (self.SubWater - self.oldSubWater)) * (1-self.GlacFrac) + (self.TotalSnowStore-OldTotalSnowStore)

		#-每个时间步的水量平衡
		if self.GroundFLAG:
			waterbalance = Precip - ActETact - self.BaseR - self.RainR - self.SnowR - self.GlacR - dS
		else:
			waterbalance = Precip - ActETact - self.BaseR - self.RainR - self.SnowR - dS - self.SeePage
		self.reporting.reporting(self, pcr, 'wbal', waterbalance)
		
		# 保存水量平衡用于输出
		self.waterbalance = waterbalance

		#-总水量平衡
		self.waterbalanceTot = self.waterbalanceTot + waterbalance
		#-报告水量平衡和累积水量平衡
		if self.wbal_TSS_FLAG and (self.RoutFLAG == 1 or self.ResFLAG == 1 or self.LakeFLAG == 1):
			self.wbalTSS.sample(pcr.catchmenttotal(waterbalance, self.FlowDir) / pcr.catchmenttotal(1., self.FlowDir))
			self.wbalTotTSS.sample(pcr.catchmenttotal(self.waterbalanceTot, self.FlowDir) / pcr.catchmenttotal(1., self.FlowDir))
		#-设置旧状态变量
		self.oldRootWater = self.RootWater
		self.oldSubWater = self.SubWater
		dS = None; del dS;
		#-水量平衡计算结束
		
		#-产沙量
		if self.SedFLAG == 1:
			#-确定日径流（毫米）
			if self.RoutFLAG == 1 or self.ResFLAG == 1 or self.LakeFLAG == 1:
				Runoff = (Q * 3600 * 24) / pcr.cellarea() * 1000
			else: 
				Runoff = TotR

			#-MUSLE模型（修正通用土壤流失方程）
			if self.SedModel == 1:
				#-读取MUSLE动态过程
				self.musle.dynamic(self, pcr, Runoff)

				#-泥沙输移
				if self.SedTransFLAG == 1:
					#-读取MUSLE泥沙输移动态过程
					self.sediment_transport.dynamic_musle(self, pcr)

			#-修正的Morgan-Morgan-Finney模型
			if self.SedModel == 2:
				#-确定输移中的土壤侵蚀量(G)
				G = self.mmf.dynamic(self, pcr, Precip, Runoff)
				
				#-泥沙输移
				if self.SedTransFLAG == 1:
					#-读取MMF泥沙输移动态过程
					self.sediment_transport.dynamic_mmf(self, pcr, Runoff, np, G)
					

		#-更新当前日期
		self.curdate = self.curdate + self.datetime.timedelta(days=1)

# SPHY类结束

# 关键修复：传递config对象给sphy类构造函数
SPHY = sphy(config)
timesteps = SPHY.timecalc.timesteps(SPHY)
RunSPHY= pcrm.DynamicFramework(SPHY,lastTimeStep= timesteps,firstTimestep= 1)
RunSPHY.run()

#-SCA双目标约束: 运行结束后计算SCA误差
if SPHY.SCA_FLAG:
	print('\n--- SCA Dual-Objective Computation ---')
	sca_result = SPHY.sca_objective.finalize(SPHY, SPHY.outpath)
	# Write combined objective to a file for calibration scripts to read
	sca_obj_path = os.path.join(SPHY.outpath, 'sca_objective.txt')
	with open(sca_obj_path, 'w') as f:
		f.write(f"sca_rmse={sca_result.get('sca_rmse', 'nan')}\n")
		f.write(f"sca_bias={sca_result.get('sca_bias', 'nan')}\n")
		f.write(f"sca_weight={sca_result.get('sca_weight', 0.3)}\n")
		f.write(f"sca_n_days={sca_result.get('n_eval_days', 0)}\n")
		f.write(f"sca_eval_period={sca_result.get('eval_period', '')}\n")

# 将tss文件移动到输出目录
tssfiles = glob.glob('*.tss')
for i in tssfiles:
	# 修复路径拼接，确保使用正确的路径分隔符
	target_path = os.path.join(SPHY.outpath, i)
	source_path = os.path.abspath(i)
	# 如果源文件和目标路径相同（CWD==outpath），跳过
	if os.path.abspath(target_path) == source_path:
		continue
	if os.path.exists(target_path):
		os.remove(target_path)
	shutil.move(i, SPHY.outpath)

toc = time.perf_counter()
dt = toc - tic
print('Simulation succesfully completed in '+str(dt)+' seconds!')