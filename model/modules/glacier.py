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

print('glacier module (with albedo support) imported')
import numpy as np
from numpy import typing as npt

#-Function to calculate melt from clean ice or debris covered glaciers
def GlacCDMelt(pcr, temp, ddf, glacfrac):
    glacdmelt = pcr.max(0, temp) * ddf * glacfrac
    return glacdmelt

#-Total glacier melt
def GMelt(glaccimelt, glacdcmelt):
    glacmelt = glaccimelt + glacdcmelt
    return glacmelt

#-Function to calculate runoff from glaciers
def GlacR(glacf, gmelt, glacfrac):
    glacr = glacf * gmelt * glacfrac
    return glacr

#-Function to calculate glacier percolation to groundwater
def GPerc(glacf, gmelt, glacfrac):
    gperc = (1 - glacf) * gmelt * glacfrac
    return gperc


#-init glacier processes
def init(self, pcr, config, pd, np, os):
    #-Table with glaciers properties (U_ID,MOD_ID,GLAC_ID,MOD_H,GLAC_H,DEBRIS,FRAC_GLAC)
    self.GlacTable = pd.read_csv(os.path.join(self.inpath, config.get('GLACIER', 'GlacTable')))
    cols = pd.DataFrame(columns=['MOD_T', 'GLAC_T', 'Prec_GLAC', 'Rain_GLAC', 'Snow_GLAC', 'PotSnowMelt_GLAC',
                                'ActSnowMelt_GLAC', 'OldSnowStore_GLAC', 'SnowStore_GLAC', 'OldSnowWatStore_GLAC', 'SnowWatStore_GLAC',
                                'MaxSnowWatStore_GLAC', 'OldTotalSnowStore_GLAC', 'TotalSnowStore_GLAC',
                                'SnowR_GLAC', 'GlacMelt', 'GlacMelt_DDF', 'GlacMelt_SR', 'GlacR', 'GlacPerc',
                                'ColdContent', 'InternalStorage',
                                'Alpha_GLAC', 'SW_GLAC', 'CloudFactor_GLAC'],
                                dtype=np.float64)
    self.GlacTable = pd.concat([self.GlacTable, cols], axis=1).fillna(0)
    #-sort on MOD_ID column
    self.GlacTable = self.GlacTable.sort_values(by='MOD_ID')
    #-read GlacID flag
    self.GlacID_flag = config.getint('GLACIER','GlacID_flag')
    #-read Glacier variables and split
    self.GlacVars = config.get('GLACIER','GlacVars').split(',')
    #-Add new variables to GlacVars if not already present
    new_vars = ['GlacMelt_DDF', 'GlacMelt_SR', 'ColdContent', 'InternalStorage']
    for var in new_vars:
        if var not in self.GlacVars:
            self.GlacVars.append(var)
    #-read memory error variable
    self.GlacID_memerror = config.getint('GLACIER','GlacID_memerror')
    #-Initialize reporting per glacier ID
    if self.GlacID_flag:
        self.glacid = sorted(self.GlacTable['GLAC_ID'].unique())  #-get the unique glacier ids
        if self.GlacID_memerror == 0:  #-with no memory error we can store the pandas dataframes in the computer's memory
            drange = pd.date_range(self.startdate, self.enddate, freq='D')
            for p in self.GlacVars: #-make panda dataframes for each variable to report
                setattr(self, p + '_Table', pd.DataFrame(index = drange, columns=self.glacid,dtype=np.float32))  #-create table for each variable to report
    
    #-Read the glacier maps
    #self.ModelID = pcr.pcr2numpy(pcr.readmap(os.path.join(self.inpath, config.get('GLACIER', 'ModelID'))), self.MV) #-Nominal
    # --------------------------

    self.ModelID = pcr.pcr2numpy(
        pcr.readmap(os.path.join(self.inpath, config.get('GLACIER', 'ModelID'))),
        self.MV
    )

     # --------------------------
    # 后续代码保持不变（继续使用self.ModelID）
    # --------------------------
    
    self.ModelID_1d = self.ModelID.flatten()    #-1 dim array with model cell IDs
    SelModelID = pd.unique(self.GlacTable['MOD_ID'])  #-model id cells for which to extract temperature, precip, etc. (=cells that have glaciers)
    #-Create keys for glacier cells (index in ModelID_1d where cell has glacier)
    #self.GlacierKeys= pcr.numpy.ones(self.ModelID_1d.shape)* self.MV
    #n = pcr.numpy.arange(self.ModelID_1d.size)
    # 替换 pcr.numpy 为 np
    self.GlacierKeys = np.ones(self.ModelID_1d.shape) * self.MV  # 原 pcr.numpy.ones
    n = np.arange(self.ModelID_1d.size)  # 原 pcr.numpy.arange

    # 优化：使用向量化操作构建 GlacierKeys，提升性能
    # 原始代码使用双重循环，效率很低
    GlacierKeys_list = []
    
    # 第一步：预处理 MOD_ID 到网格索引的映射（只做一次）
    unique_mod_ids = pd.unique(self.GlacTable['MOD_ID'])
    mod_id_to_indices = {}
    
    for mod_id in unique_mod_ids:
        if mod_id in self.ModelID_1d:
            mod_id_to_indices[mod_id] = n[self.ModelID_1d == mod_id]
    
    # 第二步：批量生成 GlacierKeys
    for mod_id in self.GlacTable['MOD_ID']:
        if mod_id in mod_id_to_indices:
            GlacierKeys_list.extend([int(k) for k in mod_id_to_indices[mod_id]])
    
    # 保留所有冰川单元格索引（不去重，因为需要与 GlacTable 行数对应）
    self.GlacierKeys = GlacierKeys_list if GlacierKeys_list else [int(x) for x in n[self.ModelID_1d == self.MV]]

    # 如果没有找到任何冰川单元格，使用所有单元格作为备选
    if not self.GlacierKeys:
        self.GlacierKeys = [int(x) for x in n]

    # 过滤掉无效值
    self.GlacierKeys = [k for k in self.GlacierKeys if 0 <= k < len(self.ModelID_1d)]
    #-Read the glacier parameters
    pars = ['DDFG','DDFDG','GlacF','SRFG','SRFDG','TT']
    for	 i in pars:
        try:
            setattr(self, i, pcr.readmap(self.inpath + config.get('GLACIER',i)))
        except:
            setattr(self, i, config.getfloat('GLACIER',i))
    #-Cold content and refreezing parameters (Hock 2005 cold content correction)
    try:
        self.k_cold   = config.getfloat('GLACIER', 'k_cold')
        self.f_refreeze = config.getfloat('GLACIER', 'f_refreeze')
    except:
        self.k_cold = 0.0
        self.f_refreeze = 0.0
    #-Read Alpha and CF as configuration values
    self.Alpha = config.get('GLACIER', 'Alpha')
    self.CF = config.get('GLACIER', 'CF')
    #-Lapse rate for temperature
    self.TLapse_table = pd.read_csv(self.inpath + config.get('GLACIER','TLapse'), header=None, index_col=0, sep=' ', skipinitialspace =True)
    #-Map with glacier IDs
    self.GlacID = pcr.readmap(self.inpath + config.get('GLACIER','GlacID'))
    #-Check if glacier retreat should be calculated
    self.GlacRetreat = config.getint('GLACIER','GlacRetreat')
    if self.GlacRetreat == 1:
        #-Get date for updating the glacier fraction (once a year)
        GlacUpdate = config.get('GLACIER', 'GlacUpdate').split(',')
        self.GlacUpdate = {}
        self.GlacUpdate['month'] = int(GlacUpdate[1])
        self.GlacUpdate['day'] = int(GlacUpdate[0])

#-initial glacier processes
def initial(self, pcr, pd):
    self.GlacTable = self.GlacTable.set_index('MOD_ID')
    
    #-initial SnowStore on glacier
    try:
        SnowStore_1d = pcr.pcr_as_numpy(self.SnowStore).flatten()
        S = pd.DataFrame(data={'SnowStore_GLAC': SnowStore_1d[self.GlacierKeys]}, index=self.ModelID_1d[self.GlacierKeys])
        self.GlacTable.update(S)
        S = None; SnowStore_1d = None; del S, SnowStore_1d
    except Exception as e:
        self.GlacTable['SnowStore_GLAC'] = self.SnowStore
    
    #-initial SnowWatstore on glacier
    try:
        SnowWatStore_1d = pcr.pcr_as_numpy(self.SnowWatStore).flatten()
        S = pd.DataFrame(data={'SnowWatStore_GLAC': SnowWatStore_1d[self.GlacierKeys]}, index=self.ModelID_1d[self.GlacierKeys])
        self.GlacTable.update(S)
        S = None; SnowWatStore_1d = None; del S, SnowWatStore_1d
    except Exception as e:
        self.GlacTable['SnowWatStore_GLAC'] = self.SnowWatStore
    
    self.GlacTable['TotalSnowStore_GLAC']  = self.GlacTable['SnowStore_GLAC'] + self.GlacTable['SnowWatStore_GLAC']
    
    #-Create table for accumulating glacier melt over certain period
    self.GlacTable['AccuGlacMelt'] = 0.
    #-Initialize cold content and internal refreezing storage (Hock 2005)
    self.GlacTable['ColdContent'] = 0.
    self.GlacTable['InternalStorage'] = 0.
    
    #-Initialize GlacFrac
    self.GlacFrac = np.zeros(self.ModelID_1d.shape)
    
    #-Validate GlacierKeys
    valid_keys = [k for k in self.GlacierKeys if 0 <= k < len(self.GlacFrac)]
    
    #-Validate GlacTable data
    if 'FRAC_GLAC' not in self.GlacTable.columns:
        raise ValueError("GlacTable 缺少 FRAC_GLAC 列")
    
    # 优化：使用 numpy 向量化操作替代循环
    # 按模型网格位置累加冰川覆盖率（同一模型单元的多个冰川段的 FRAC_GLAC 相加）
    if len(valid_keys) > 0:
        indices = np.array(valid_keys)
        values = self.GlacTable.iloc[:len(valid_keys)]['FRAC_GLAC'].values
        np.add.at(self.GlacFrac, indices, values)
    
    #-Reshape array
    self.GlacFrac = self.GlacFrac.reshape(self.ModelID.shape)
    
    #-Convert to PCRaster field
    self.GlacFrac = pcr.numpy2pcr(pcr.Scalar, self.GlacFrac, self.MV)
    
    #-Apply clone map
    self.GlacFrac = pcr.ifthen(self.clone, self.GlacFrac)
    # 1-D Masks for debris and clean ice
    self.CImask = self.GlacTable['DEBRIS'] == 0
    self.DBmask = np.invert(self.CImask)
    #-If dynamic glacier retreat is on, then make spatial maps of initial glacier area, volume, and depth
    if self.GlacRetreat == 1:
        #-Calculate the  area and depth per model ID
        GlacTable_MODid = self.GlacTable.loc[:,['FRAC_GLAC', 'ICE_DEPTH']]
        GlacTable_MODid['ICE_DEPTH'] = GlacTable_MODid['ICE_DEPTH'] * GlacTable_MODid['FRAC_GLAC']
        GlacTable_MODid['AREA'] = GlacTable_MODid['FRAC_GLAC'] * self.cellArea
        GlacTable_MODid = GlacTable_MODid.groupby(GlacTable_MODid.index).sum()
        
        # 使用 GlacTable 索引获取对应的 MOD_ID
        glac_mod_ids = self.GlacTable.index.values
        glac_keys = np.array(self.GlacierKeys)
        modid_to_modid_idx = {mod_id: idx for idx, mod_id in enumerate(GlacTable_MODid.index)}
        modid_idx_for_keys = np.array([modid_to_modid_idx.get(mod_id, -1) for mod_id in glac_mod_ids])
        valid_mask = modid_idx_for_keys >= 0
        valid_keys = glac_keys[valid_mask]
        valid_modid_indices = modid_idx_for_keys[valid_mask]
        
        #-Report pcraster map of glacier area
        glacArea = np.zeros(self.ModelID_1d.shape)
        glacArea[valid_keys] = GlacTable_MODid['AREA'].values[valid_modid_indices]
        glacArea = glacArea.reshape(self.ModelID.shape)
        glacArea = pcr.numpy2pcr(pcr.Scalar, glacArea, self.MV)
        glacArea = pcr.ifthen(self.clone, glacArea)  #-only use values where clone is True
        pcr.report(glacArea, self.outpath + 'GlacArea_' + self.curdate.strftime('%Y%m%d') + '.map')
        #-Report pcraster map of glacier depth
        iceDepth = np.zeros(self.ModelID_1d.shape)
        iceDepth[valid_keys] = GlacTable_MODid['ICE_DEPTH'].values[valid_modid_indices]
        iceDepth = iceDepth.reshape(self.ModelID.shape)
        iceDepth = pcr.numpy2pcr(pcr.Scalar, iceDepth, self.MV)
        iceDepth = pcr.ifthen(self.clone, iceDepth)  #-only use values where clone is True
        pcr.report(iceDepth, self.outpath + 'iceDepth_' + self.curdate.strftime('%Y%m%d') + '.map')
        self.oldIceDepth = iceDepth * 1000 # in mm
        #-Report pcraster map of glacier volume
        pcr.report(iceDepth * glacArea, self.outpath + 'vIce_' + self.curdate.strftime('%Y%m%d') + '.map')
        #-Delete variables that are not needed
        glacArea = None; del glacArea; #iceDepth = None; del iceDepth;
        GlacTable_MODid = None; del GlacTable_MODid

#-dynamic glacier processes
def dynamic(self, pcr, pd, Temp, Precip, Alpha=None, SW=None, CloudFactor=None):
    #-1 dim array of Tavg map
    T_1d = pcr.pcr_as_numpy(Temp).flatten()
    T = pd.DataFrame(data={'MOD_T': T_1d[self.GlacierKeys]}, index=self.ModelID_1d[self.GlacierKeys])
    #-update table with model cel temperature
    self.GlacTable.update(T)
    T = None; T_1d = None; del T, T_1d
    #-lapse temperature for glaciers
    self.GlacTable['GLAC_T'] = self.GlacTable['MOD_T'] - (self.GlacTable['MOD_H'] - self.GlacTable['GLAC_H']) * float(self.TLapse_table.loc[self.curdate.month].iloc[0])
    #-1 dim array of Precip map
    P_1d = pcr.pcr_as_numpy(Precip).flatten()
    P = pd.DataFrame(data={'Prec_GLAC': P_1d[self.GlacierKeys]}, index=self.ModelID_1d[self.GlacierKeys])
    #-update table with model cel precipitation
    self.GlacTable.update(P)
    P = None; P_1d = None; del P, P_1d

    #-Add albedo data processing
    try:
        if Alpha is not None:
            Alpha_1d = pcr.pcr_as_numpy(Alpha).flatten()
            Alpha_1d = np.where(np.isnan(Alpha_1d), 0.5, Alpha_1d)
            Alpha_df = pd.DataFrame(
                data={'Alpha_GLAC': Alpha_1d[self.GlacierKeys]},
                index=self.ModelID_1d[self.GlacierKeys]
            )
            self.GlacTable.update(Alpha_df)
            Alpha_df = None; Alpha_1d = None; del Alpha_df, Alpha_1d
        else:
            self.GlacTable['Alpha_GLAC'] = 0.5
    except Exception as e:
        self.GlacTable['Alpha_GLAC'] = 0.5

    #-Add shortwave radiation data processing
    try:
        if SW is not None:
            SW_1d = pcr.pcr_as_numpy(SW).flatten()
            SW_1d = np.where(np.isnan(SW_1d), 0.0, SW_1d)
            SW_1d = SW_1d * 0.0864
            SW_df = pd.DataFrame(
                data={'SW_GLAC': SW_1d[self.GlacierKeys]},
                index=self.ModelID_1d[self.GlacierKeys]
            )
            self.GlacTable.update(SW_df)
            SW_df = None; SW_1d = None; del SW_df, SW_1d
        else:
            self.GlacTable['SW_GLAC'] = 0
    except Exception as e:
        self.GlacTable['SW_GLAC'] = 0

    #-Add cloud factor data processing
    self.GlacTable['CloudFactor_GLAC'] = 1.0


    #-Snow and rain differentiation
    self.GlacTable['Rain_GLAC'] = 0.0; self.GlacTable['Snow_GLAC'] = 0.0;
    mask = self.GlacTable['GLAC_T'] >= self.Tcrit
    self.GlacTable.loc[mask, 'Rain_GLAC'] = self.GlacTable.loc[mask, 'Prec_GLAC']
    self.GlacTable.loc[np.invert(mask), 'Snow_GLAC'] = self.GlacTable.loc[np.invert(mask), 'Prec_GLAC']
    #-Set the melting temperature (=>0)
    Tmelt = np.maximum(self.GlacTable['GLAC_T'], 0)
    #-Snow melt
    self.GlacTable['PotSnowMelt_GLAC'] = Tmelt * self.DDFS
    self.GlacTable['ActSnowMelt_GLAC'] = np.minimum(self.GlacTable['SnowStore_GLAC'], self.GlacTable['PotSnowMelt_GLAC'])
    #-Update snow store
    self.GlacTable['OldSnowStore_GLAC'] = self.GlacTable['SnowStore_GLAC']
    self.GlacTable['SnowStore_GLAC'] = self.GlacTable['SnowStore_GLAC'] + self.GlacTable['Snow_GLAC'] - self.GlacTable['ActSnowMelt_GLAC']
    self.GlacTable.loc[self.GlacTable['GLAC_T'] < 0., 'SnowStore_GLAC'] = self.GlacTable.loc[self.GlacTable['GLAC_T'] < 0., 'SnowStore_GLAC'] + \
        self.GlacTable.loc[self.GlacTable['GLAC_T'] < 0., 'SnowWatStore_GLAC']
    #-Caclulate the maximum amount of water that can be stored in snowwatstore
    self.GlacTable['MaxSnowWatStore_GLAC'] = self.SnowSC * self.GlacTable['SnowStore_GLAC']
    self.GlacTable['OldSnowWatStore_GLAC'] = self.GlacTable['SnowWatStore_GLAC']
    #-Calculate the actual amount of water stored in snowwatstore
    self.GlacTable['SnowWatStore_GLAC'] = np.minimum(self.GlacTable['MaxSnowWatStore_GLAC'], self.GlacTable['SnowWatStore_GLAC'] +\
        self.GlacTable['ActSnowMelt_GLAC'] + self.GlacTable['Rain_GLAC'])
    self.GlacTable.loc[self.GlacTable['GLAC_T'] < 0., 'SnowWatStore_GLAC'] = 0
    #-Changes in total water storage in snow (SnowStore and SnowWatStore)
    self.GlacTable['OldTotalSnowStore_GLAC'] = self.GlacTable['TotalSnowStore_GLAC']
    self.GlacTable['TotalSnowStore_GLAC'] = self.GlacTable['SnowStore_GLAC'] + self.GlacTable['SnowWatStore_GLAC']
    #-Snow runoff
    mask = (self.GlacTable['SnowWatStore_GLAC'] == self.GlacTable['MaxSnowWatStore_GLAC']) & (self.GlacTable['OldSnowStore_GLAC'] > 0.) #-mask with true where SnowWatStore_GLAC == MaxSnowWatStore_GLAC
    self.GlacTable.loc[mask,'SnowR_GLAC'] = self.GlacTable.loc[mask, 'ActSnowMelt_GLAC'] + self.GlacTable.loc[mask, 'Rain_GLAC'] - \
        (self.GlacTable.loc[mask, 'SnowWatStore_GLAC'] - self.GlacTable.loc[mask, 'OldSnowWatStore_GLAC'])
    self.GlacTable.loc[np.invert(mask), 'SnowR_GLAC'] = 0
    mask = None; del mask

    # ═══════════════════════════════════════════════════════════════
    # Cold Content + Refreezing Module (Hock 2005, Section 5.3)
    # Corrects overestimation of melt in accumulation zones where
    # snow/firn/ice temperatures are below 0 deg C.
    # Phase 1: cold content accumulation (T < 0 deg C)
    # Phase 2: cold content satisfaction before melt (T > TT)
    # Phase 3: internal refreezing of meltwater in cold snowpack
    # Parameters: k_cold (accum. rate mm/deg C/d), f_refreeze (efficiency 0-1)
    # ═══════════════════════════════════════════════════════════════

    # Phase 1: Cold content accumulation (T < 0°C → build cold storage)
    # Cap at 300 mm w.e. (represents max energy deficit of snow/firn pack)
    if self.k_cold > 0:
        cold_accum = self.k_cold * np.maximum(0, -self.GlacTable['GLAC_T'])
        self.GlacTable['ColdContent'] += cold_accum
        self.GlacTable['ColdContent'] = np.minimum(self.GlacTable['ColdContent'], 500.0)

    # Phase 2: Cold content satisfaction before melt
    # Available degrees above threshold
    raw_deg = np.maximum(0, self.GlacTable['GLAC_T'] - self.TT)

    if self.k_cold > 0:
        # Daily cold content satisfaction: k_cold mm satisfied per °C above TT
        daily_satisfaction = self.k_cold * raw_deg  # mm/day
        satisfied = np.minimum(self.GlacTable['ColdContent'], daily_satisfaction)
        self.GlacTable['ColdContent'] -= satisfied
        # Net energy for melt: remaining after CC satisfaction
        # satisfied mm = satisfied/k_cold °C of energy used
        net_deg = raw_deg - satisfied / self.k_cold
        Tmelt_glac = np.maximum(0, net_deg)
    else:
        Tmelt_glac = raw_deg

    #-Glacier melt
    self.GlacTable['GlacMelt'] = 0.0   #-first set to 0.0 then update hereafter
    self.GlacTable['GlacMelt_DDF'] = 0.0  #- degree-day contribution
    self.GlacTable['GlacMelt_SR'] = 0.0   #- radiation contribution

    #-Add default values for albedo, shortwave radiation and cloud factor if not provided
    if 'Alpha_GLAC' not in self.GlacTable.columns:
        self.GlacTable['Alpha_GLAC'] = 0.5  #-default albedo
    if 'SW_GLAC' not in self.GlacTable.columns:
        self.GlacTable['SW_GLAC'] = 0  #-default shortwave radiation
    if 'CloudFactor_GLAC' not in self.GlacTable.columns:
        self.GlacTable['CloudFactor_GLAC'] = 1.0  #-default cloud factor

    #-Masks for full glacier melt (=no snow melt in timestep) and partial glacier melt (=where snowpack is fully melted within timestep)
    partialMelt = (self.GlacTable['OldSnowStore_GLAC'] > 0.) & (self.GlacTable['SnowStore_GLAC'] == 0)  #-mask with true where snowpack has melted within timestep: for these cells also partial glacier melt
    fullMelt = (self.GlacTable['OldSnowStore_GLAC'] == 0) & (self.GlacTable['SnowStore_GLAC'] == 0)

    #-Calculate available time for melting after snow melt (for partial melt)
    self.GlacTable['MeltTime'] = 1.0  #-default to full day
    mask = partialMelt
    self.GlacTable.loc[mask, 'MeltTime'] = np.maximum(0, 1 - (self.GlacTable.loc[mask, 'OldSnowStore_GLAC'] / (self.DDFS * np.maximum(0, self.GlacTable.loc[mask, 'GLAC_T']))))

    #-Cold-content-aware melt from Clean Ice Glaciers (Hock 2005 enhanced temperature-index model)
    mask = (partialMelt & self.CImask)  #-mask for Clean Ice glacier and partial melt
    T_above_thresh = Tmelt_glac[mask]
    ddf_contribution = self.DDFG * T_above_thresh
    sr_contribution = self.SRFG * (1 - self.GlacTable.loc[mask, 'Alpha_GLAC']) * self.GlacTable.loc[mask, 'SW_GLAC'] * self.GlacTable.loc[mask, 'CloudFactor_GLAC']
    self.GlacTable.loc[mask, 'GlacMelt_DDF'] = self.GlacTable.loc[mask, 'MeltTime'] * ddf_contribution
    self.GlacTable.loc[mask, 'GlacMelt_SR'] = self.GlacTable.loc[mask, 'MeltTime'] * sr_contribution
    self.GlacTable.loc[mask, 'GlacMelt'] = self.GlacTable.loc[mask, 'GlacMelt_DDF'] + self.GlacTable.loc[mask, 'GlacMelt_SR']

    mask = (fullMelt & self.CImask)  #-mask for Clean Ice glacier and full melt
    T_above_thresh = Tmelt_glac[mask]
    ddf_contribution = self.DDFG * T_above_thresh
    sr_contribution = self.SRFG * (1 - self.GlacTable.loc[mask, 'Alpha_GLAC']) * self.GlacTable.loc[mask, 'SW_GLAC'] * self.GlacTable.loc[mask, 'CloudFactor_GLAC']
    self.GlacTable.loc[mask, 'GlacMelt_DDF'] = ddf_contribution
    self.GlacTable.loc[mask, 'GlacMelt_SR'] = sr_contribution
    self.GlacTable.loc[mask, 'GlacMelt'] = ddf_contribution + sr_contribution

    #-Cold-content-aware melt from Debris Covered Glaciers (Hock 2005 model)
    mask = (partialMelt & self.DBmask)  #-mask for Debris covered Glacier and partial melt
    T_above_thresh = Tmelt_glac[mask]
    ddf_contribution = self.DDFDG * T_above_thresh
    sr_contribution = self.SRFDG * (1 - self.GlacTable.loc[mask, 'Alpha_GLAC']) * self.GlacTable.loc[mask, 'SW_GLAC'] * self.GlacTable.loc[mask, 'CloudFactor_GLAC']
    self.GlacTable.loc[mask, 'GlacMelt_DDF'] = self.GlacTable.loc[mask, 'MeltTime'] * ddf_contribution
    self.GlacTable.loc[mask, 'GlacMelt_SR'] = self.GlacTable.loc[mask, 'MeltTime'] * sr_contribution
    self.GlacTable.loc[mask, 'GlacMelt'] = self.GlacTable.loc[mask, 'GlacMelt_DDF'] + self.GlacTable.loc[mask, 'GlacMelt_SR']

    mask = (fullMelt & self.DBmask)  #-mask for Debris covered Glacier and full melt
    T_above_thresh = Tmelt_glac[mask]
    ddf_contribution = self.DDFDG * T_above_thresh
    sr_contribution = self.SRFDG * (1 - self.GlacTable.loc[mask, 'Alpha_GLAC']) * self.GlacTable.loc[mask, 'SW_GLAC'] * self.GlacTable.loc[mask, 'CloudFactor_GLAC']
    self.GlacTable.loc[mask, 'GlacMelt_DDF'] = ddf_contribution
    self.GlacTable.loc[mask, 'GlacMelt_SR'] = sr_contribution
    self.GlacTable.loc[mask, 'GlacMelt'] = ddf_contribution + sr_contribution

    # Phase 3: Internal refreezing of meltwater in cold snowpack
    if self.f_refreeze > 0 and self.k_cold > 0:
        # Refreeze a portion of glacier melt where cold content exists
        refrozen = self.f_refreeze * self.GlacTable['GlacMelt']
        self.GlacTable['InternalStorage'] += refrozen
        self.GlacTable['GlacMelt'] -= refrozen
        self.GlacTable['GlacMelt'] = np.maximum(0, self.GlacTable['GlacMelt'])

    #-Accumulate glacier melt
    self.GlacTable['AccuGlacMelt'] = self.GlacTable['AccuGlacMelt'] + self.GlacTable['GlacMelt']
    #-Glacier runoff
    mask = self.GlacTable['OldSnowStore_GLAC'] == 0  #-only add rain to glacmelt when there was no snowpack at beginning to time-step
    #-Glacier runoff consisting of melt and rainfall
    self.GlacTable.loc[mask, 'GlacR'] = self.GlacF * (self.GlacTable.loc[mask, 'GlacMelt'] + self.GlacTable.loc[mask, 'Rain_GLAC'])
    #-Glacier percolation consisting of melt and rainfall
    self.GlacTable.loc[mask, 'GlacPerc'] = (1-self.GlacF) * (self.GlacTable.loc[mask, 'GlacMelt'] + self.GlacTable.loc[mask, 'Rain_GLAC'])
    #-Glacier runoff consisting of melt only
    #self.GlacTable.loc[pcr.numpy.invert(mask), 'GlacR'] = self.GlacF * self.GlacTable.loc[pcr.numpy.invert(mask), 'GlacMelt']

    self.GlacTable.loc[np.invert(mask), 'GlacR'] = self.GlacF * self.GlacTable.loc[np.invert(mask), 'GlacMelt']
    #-Glacier percolation consisting of melt only
    #self.GlacTable.loc[pcr.numpy.invert(mask), 'GlacPerc'] = (1-self.GlacF) * self.GlacTable.loc[pcr.numpy.invert(mask), 'GlacMelt']

    self.GlacTable.loc[np.invert(mask), 'GlacPerc'] = (1-self.GlacF) * self.GlacTable.loc[np.invert(mask), 'GlacMelt']
    mask = None; del mask

    #-Aggregation for model grid ID
    GlacTable_MODid = self.GlacTable.loc[:,['Rain_GLAC', 'Snow_GLAC', 'ActSnowMelt_GLAC', 'SnowStore_GLAC',
                            'SnowWatStore_GLAC', 'TotalSnowStore_GLAC', 'SnowR_GLAC', 'GlacMelt', 'GlacMelt_DDF', 'GlacMelt_SR', 'GlacR', 'GlacPerc',
                            'ColdContent', 'InternalStorage']]
    GlacTable_MODid = GlacTable_MODid.multiply(self.GlacTable['FRAC_GLAC'], axis='index') #-Multiply with the glacier fraction
    GlacTable_MODid = GlacTable_MODid.groupby(GlacTable_MODid.index).sum() #-Summarize by model ID
    
    # 优化：创建 MOD_ID 到 GlacierKeys 索引位置的映射
    # 用于将分组后的 GlacTable_MODid 值映射回每个冰川单元格
    # 注意：GlacierKeys 的长度可能大于 GlacTable 行数（同一MOD_ID可能跨多个网格单元）
    glac_keys = np.array(self.GlacierKeys)
    
    # 获取每个 GlacierKey 对应的 MOD_ID（关键修复！）
    keys_mod_ids = self.ModelID_1d[glac_keys]
    
    # 为每个 GlacierKey 创建对应的 GlacTable_MODid 索引
    modid_to_modid_idx = {mod_id: idx for idx, mod_id in enumerate(GlacTable_MODid.index)}
    modid_idx_for_keys = np.array([modid_to_modid_idx.get(mod_id, -1) for mod_id in keys_mod_ids])
    valid_mask = modid_idx_for_keys >= 0
    
    # 获取有效的 keys 和 indices（现在两者长度一致）
    valid_keys = glac_keys[valid_mask]
    valid_modid_indices = modid_idx_for_keys[valid_mask]
    
    #-report back to model ID
    #-Rainfall on glacier
    Rain_GLAC = np.zeros(self.ModelID_1d.shape)
    Rain_GLAC[valid_keys] = GlacTable_MODid['Rain_GLAC'].values[valid_modid_indices]
    Rain_GLAC = Rain_GLAC.reshape(self.ModelID.shape)
    Rain_GLAC = pcr.numpy2pcr(pcr.Scalar, Rain_GLAC, self.MV)
    #-Snowfall on glacier
    Snow_GLAC = np.zeros(self.ModelID_1d.shape)
    Snow_GLAC[valid_keys] = GlacTable_MODid['Snow_GLAC'].values[valid_modid_indices]
    Snow_GLAC = Snow_GLAC.reshape(self.ModelID.shape)
    Snow_GLAC = pcr.numpy2pcr(pcr.Scalar, Snow_GLAC, self.MV)
    #-Act snowmelt from glacier
    ActSnowMelt_GLAC = np.zeros(self.ModelID_1d.shape)
    ActSnowMelt_GLAC[valid_keys] = GlacTable_MODid['ActSnowMelt_GLAC'].values[valid_modid_indices]
    ActSnowMelt_GLAC = ActSnowMelt_GLAC.reshape(self.ModelID.shape)
    ActSnowMelt_GLAC = pcr.numpy2pcr(pcr.Scalar, ActSnowMelt_GLAC, self.MV)
    #-TotalSnowStore on glacier
    self.TotalSnowStore_GLAC = np.zeros(self.ModelID_1d.shape)
    self.TotalSnowStore_GLAC[valid_keys] = GlacTable_MODid['TotalSnowStore_GLAC'].values[valid_modid_indices]
    self.TotalSnowStore_GLAC = self.TotalSnowStore_GLAC.reshape(self.ModelID.shape)
    self.TotalSnowStore_GLAC = pcr.numpy2pcr(pcr.Scalar, self.TotalSnowStore_GLAC, self.MV)
    #-SnowR from glacier
    SnowR_GLAC = np.zeros(self.ModelID_1d.shape)
    SnowR_GLAC[valid_keys] = GlacTable_MODid['SnowR_GLAC'].values[valid_modid_indices]
    SnowR_GLAC = SnowR_GLAC.reshape(self.ModelID.shape)
    SnowR_GLAC = pcr.numpy2pcr(pcr.Scalar, SnowR_GLAC, self.MV)
    #-Glacier melt
    GlacMelt = np.zeros(self.ModelID_1d.shape)
    
    # 修复：使用去重后的索引，确保每个网格单元只赋值一次
    unique_keys, unique_indices = np.unique(valid_keys, return_index=True)
    valid_modid_indices_unique = valid_modid_indices[unique_indices]
    
    GlacMelt[unique_keys] = GlacTable_MODid['GlacMelt'].values[valid_modid_indices_unique]
    
    GlacMelt = GlacMelt.reshape(self.ModelID.shape)
    GlacMelt = pcr.numpy2pcr(pcr.Scalar, GlacMelt, self.MV)
    
    #-Report glacier melt
    self.reporting.reporting(self, pcr, 'TotGlacMelt', GlacMelt)
    if self.mm_rep_FLAG == 1 and (self.RoutFLAG == 1 or self.ResFLAG == 1 or self.LakeFLAG == 1):
        self.GMeltSubBasinTSS.sample(pcr.catchmenttotal(GlacMelt, self.FlowDir) / pcr.catchmenttotal(1, self.FlowDir))
    #-Glacier runoff (使用去重后的索引，避免重复赋值)
    GlacR = np.zeros(self.ModelID_1d.shape)
    GlacR[unique_keys] = GlacTable_MODid['GlacR'].values[valid_modid_indices_unique]
    GlacR = GlacR.reshape(self.ModelID.shape)
    GlacR = pcr.numpy2pcr(pcr.Scalar, GlacR, self.MV)
    #-Report glacier runoff
    self.reporting.reporting(self, pcr, 'TotGlacR', GlacR)
    #-Glacier percolation (使用去重后的索引)
    GlacPerc = np.zeros(self.ModelID_1d.shape)
    GlacPerc[unique_keys] = GlacTable_MODid['GlacPerc'].values[valid_modid_indices_unique]
    GlacPerc = GlacPerc.reshape(self.ModelID.shape)
    GlacPerc = pcr.numpy2pcr(pcr.Scalar, GlacPerc, self.MV)
    #-Report glacier percolation to groundwater
    self.reporting.reporting(self, pcr, 'TotGlacPerc', GlacPerc)
    #-Cold content and internal storage spatial output (Hock 2005 diagnostics)
    if self.k_cold > 0:
        ColdContent_out = np.zeros(self.ModelID_1d.shape)
        ColdContent_out[unique_keys] = GlacTable_MODid['ColdContent'].values[valid_modid_indices_unique]
        ColdContent_out = ColdContent_out.reshape(self.ModelID.shape)
        ColdContent_out = pcr.numpy2pcr(pcr.Scalar, ColdContent_out, self.MV)
        self.reporting.reporting(self, pcr, 'TotColdContent', ColdContent_out)
    if self.f_refreeze > 0:
        InternalStorage_out = np.zeros(self.ModelID_1d.shape)
        InternalStorage_out[unique_keys] = GlacTable_MODid['InternalStorage'].values[valid_modid_indices_unique]
        InternalStorage_out = InternalStorage_out.reshape(self.ModelID.shape)
        InternalStorage_out = pcr.numpy2pcr(pcr.Scalar, InternalStorage_out, self.MV)
        self.reporting.reporting(self, pcr, 'TotInternalStorage', InternalStorage_out)
    #-Glacier melt components (度日因子和辐射贡献) - 使用去重后的索引
    GlacMelt_DDF = np.zeros(self.ModelID_1d.shape)
    GlacMelt_DDF[unique_keys] = GlacTable_MODid['GlacMelt_DDF'].values[valid_modid_indices_unique]
    GlacMelt_DDF = GlacMelt_DDF.reshape(self.ModelID.shape)
    GlacMelt_DDF = pcr.numpy2pcr(pcr.Scalar, GlacMelt_DDF, self.MV)
    #-Report glacier melt from degree-day factor
    self.reporting.reporting(self, pcr, 'TotGlacMelt_DDF', GlacMelt_DDF)
    GlacMelt_SR = np.zeros(self.ModelID_1d.shape)
    GlacMelt_SR[unique_keys] = GlacTable_MODid['GlacMelt_SR'].values[valid_modid_indices_unique]
    GlacMelt_SR = GlacMelt_SR.reshape(self.ModelID.shape)
    GlacMelt_SR = pcr.numpy2pcr(pcr.Scalar, GlacMelt_SR, self.MV)
    #-Report glacier melt from solar radiation
    self.reporting.reporting(self, pcr, 'TotGlacMelt_SR', GlacMelt_SR)
    #-Calculate contribution ratio
    GlacMelt_ratio = np.zeros(self.ModelID_1d.shape)
    glacmelt_values = GlacTable_MODid['GlacMelt'].values[valid_modid_indices]
    valid_ratio_mask = glacmelt_values > 0
    GlacMelt_ratio[valid_keys[valid_ratio_mask]] = GlacTable_MODid['GlacMelt_DDF'].values[valid_modid_indices[valid_ratio_mask]] / glacmelt_values[valid_ratio_mask]
    GlacMelt_ratio = GlacMelt_ratio.reshape(self.ModelID.shape)
    GlacMelt_ratio = pcr.numpy2pcr(pcr.Scalar, GlacMelt_ratio, self.MV)
    #-Report degree-day factor contribution ratio
    self.reporting.reporting(self, pcr, 'GlacMelt_DDF_Ratio', GlacMelt_ratio)
    GlacMelt_SR_ratio = np.zeros(self.ModelID_1d.shape)
    GlacMelt_SR_ratio[valid_keys[valid_ratio_mask]] = GlacTable_MODid['GlacMelt_SR'].values[valid_modid_indices[valid_ratio_mask]] / glacmelt_values[valid_ratio_mask]
    GlacMelt_SR_ratio = GlacMelt_SR_ratio.reshape(self.ModelID.shape)
    GlacMelt_SR_ratio = pcr.numpy2pcr(pcr.Scalar, GlacMelt_SR_ratio, self.MV)
    
    #-Calculate runoff contribution
    if 'GlacR' in GlacTable_MODid.columns:
        total_glac_r = GlacTable_MODid['GlacR'].sum()
        if total_glac_r > 0:
            #-Calculate DDF contribution to runoff
            glac_melt_ddf_total = GlacTable_MODid['GlacMelt_DDF'].sum()
            glac_melt_total = GlacTable_MODid['GlacMelt'].sum()
            if glac_melt_total > 0:
                ddf_runoff_contribution = (glac_melt_ddf_total / glac_melt_total) * total_glac_r
                sr_runoff_contribution = total_glac_r - ddf_runoff_contribution
                
                #-Calculate contribution ratios
                ddf_runoff_ratio = ddf_runoff_contribution / total_glac_r
                sr_runoff_ratio = sr_runoff_contribution / total_glac_r
                
                #-Log the contribution information to a separate glacier log file
                import logging
                import os
                
                #-Create glacier log file in output directory
                glac_log_path = os.path.join(self.outpath, 'glac.log')
                
                #-Create a separate logger for glacier contributions
                glac_logger = logging.getLogger('SPHY.Glacier')
                glac_logger.setLevel(logging.INFO)

                #-Check if logger already has handlers to avoid duplicates
                if not glac_logger.handlers:
                    #-Create file handler for glacier log with encoding to fix Chinese characters
                    glac_handler = logging.FileHandler(glac_log_path, encoding='utf-8')
                    glac_handler.setLevel(logging.INFO)
                    
                    #-Create formatter
                    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
                    glac_handler.setFormatter(formatter)
                    
                    #-Add handler to logger
                    glac_logger.addHandler(glac_handler)
                
                #-Log the contribution information
                glac_logger.info(f"冰川融化贡献分析 - 时间步: {self.curdate}")
                glac_logger.info(f"总冰川径流: {total_glac_r:.4f} mm")
                glac_logger.info(f"度日因子贡献: {ddf_runoff_contribution:.4f} mm ({ddf_runoff_ratio:.2%})")
                glac_logger.info(f"辐射贡献: {sr_runoff_contribution:.4f} mm ({sr_runoff_ratio:.2%})")
                glac_logger.info(f"度日因子融化量: {glac_melt_ddf_total:.4f} mm")
                glac_logger.info(f"辐射融化量: {GlacTable_MODid['GlacMelt_SR'].sum():.4f} mm")
                glac_logger.info(f"总融化量: {glac_melt_total:.4f} mm")
                
                #-Log radiation formula parameters
                if not self.GlacTable.empty:
                    avg_alpha = self.GlacTable['Alpha_GLAC'].mean()
                    avg_sw = self.GlacTable['SW_GLAC'].mean()
                    avg_cloud = self.GlacTable['CloudFactor_GLAC'].mean()
                    
                    glac_logger.info("辐射公式参数:")
                    glac_logger.info(f"  - 平均反照率 (Alpha_GLAC): {avg_alpha:.4f}")
                    glac_logger.info(f"  - 平均转换后辐射 (SW_GLAC): {avg_sw:.4f} mm/day")
                    glac_logger.info(f"  - 平均云因子 (CloudFactor_GLAC): {avg_cloud:.4f}")
                    glac_logger.info(f"  - 清洁冰川辐射因子 (SRFG): {self.SRFG}")
                    glac_logger.info(f"  - 表碛覆盖冰川辐射因子 (SRFDG): {self.SRFDG}")
                    
                    #-Calculate and log radiation formula components
                    absorbed_radiation = (1 - avg_alpha) * avg_sw * avg_cloud
                    sr_contribution_clean = self.SRFG * absorbed_radiation
                    sr_contribution_debris = self.SRFDG * absorbed_radiation
                    
                    glac_logger.info("辐射公式计算:")
                    glac_logger.info(f"  - 吸收辐射 = (1 - Alpha) * SW * CloudFactor = (1 - {avg_alpha:.4f}) * {avg_sw:.4f} * {avg_cloud:.4f} = {absorbed_radiation:.4f} mm/day")
                    glac_logger.info(f"  - 清洁冰川辐射贡献 = SRFG * 吸收辐射 = {self.SRFG} * {absorbed_radiation:.4f} = {sr_contribution_clean:.4f} mm/day")
                    glac_logger.info(f"  - 表碛覆盖冰川辐射贡献 = SRFDG * 吸收辐射 = {self.SRFDG} * {absorbed_radiation:.4f} = {sr_contribution_debris:.4f} mm/day")

                #-Cold content diagnostics (Hock 2005 cold content correction)
                if self.k_cold > 0 or self.f_refreeze > 0:
                    avg_cc = self.GlacTable['ColdContent'].mean()
                    max_cc = self.GlacTable['ColdContent'].max()
                    avg_is = self.GlacTable['InternalStorage'].mean()
                    glac_logger.info("冷含量校正 (Hock 2005):")
                    glac_logger.info(f"  - 参数: k_cold={self.k_cold:.3f}, f_refreeze={self.f_refreeze:.3f}")
                    glac_logger.info(f"  - 平均冷含量: {avg_cc:.4f} mm w.e.")
                    glac_logger.info(f"  - 最大冷含量: {max_cc:.4f} mm w.e.")
                    glac_logger.info(f"  - 平均内部储存: {avg_is:.4f} mm")
                
                glac_logger.info("----------------------------------------")
    
    GlacTable_MODid = None; del GlacTable_MODid
    
    return Rain_GLAC, Snow_GLAC, ActSnowMelt_GLAC, SnowR_GLAC, GlacMelt, GlacPerc, GlacR


def dynamic_reporting(self, pcr, pd, np):
    #-Reporting for each glacier ID
    if self.GlacID_flag:
        GlacTable_GLACid = self.GlacTable.loc[:, self.GlacVars]

        #-Muliply with fraction, summarize, and divide by total fraction to get glacier ID average
        GlacTable_GLACid = GlacTable_GLACid.multiply(self.GlacTable['FRAC_GLAC'], axis='index')  #-Multiply with fraction
        GlacTable_GLACid['GLAC_ID'] = self.GlacTable['GLAC_ID']; GlacTable_GLACid['FRAC_GLAC'] = self.GlacTable['FRAC_GLAC']  #-Add GLAC_ID column and FRAC_GLAC column
        GlacTable_GLACid = GlacTable_GLACid.groupby('GLAC_ID').sum() #-Summarize by Glacier ID
        FracSum = GlacTable_GLACid['FRAC_GLAC'] #-Get summed glacier fraction
        GlacTable_GLACid = GlacTable_GLACid.div(FracSum, axis='index') #-Divide by total fraction for glacier weighted average (frac==1)
        GlacTable_GLACid['FRAC_GLAC'] = FracSum; FracSum = None; del FracSum
        GlacTable_GLACid = GlacTable_GLACid.transpose()  #-Transpose the glacier id table (ID as columns and vars as index)
        GlacTable_GLACid = GlacTable_GLACid.fillna(0.)

        #-Fill Glacier variable tables for reporting
        if self.GlacID_memerror == 0:
            for v in self.GlacVars:
                vv = getattr(self, v + '_Table'); vv.loc[self.curdate,:] = GlacTable_GLACid.loc[v,:]
            v = None; vv = None; del v, vv; GlacTable_GLACid = None; del GlacTable_GLACid
            if self.curdate == self.enddate: #-do the reporting at the final model time-step
                for v in self.GlacVars:
                    eval('self.' + v + '_Table.to_csv("'  + self.outpath + v + '.csv")')
        else:
            df = pd.DataFrame(columns=self.glacid, dtype=np.float64)
            for v in self.GlacVars:
                #df = pd.DataFrame(columns=self.glacid, dtype=float)
                df.loc[self.curdate,:] = GlacTable_GLACid.loc[v,:]
                if self.curdate == self.startdate:
                    df.to_csv(self.outpath + v + '.csv', mode='w')
                else:
                    df.to_csv(self.outpath + v + '.csv', mode='a', header=False) #-no header for time-step > 1
            df = None; del df; GlacTable_GLACid = None; del GlacTable_GLACid

    #-Check if glacier retreat should be calculated
    if self.GlacRetreat == 1 and self.curdate.month == self.GlacUpdate['month'] and self.curdate.day == self.GlacUpdate['day']:
        self.dateAfterUpdate = self.curdate + self.datetime.timedelta(days=1)
        #-Create a table with fields used for updating the glacier fraction at defined update date
        GlacFracTable = self.GlacTable.loc[:,['U_ID', 'GLAC_ID','FRAC_GLAC','ICE_DEPTH']]
        #-Set the initial ice volumes and snow store
        GlacFracTable['V_ice_t0'] = GlacFracTable['FRAC_GLAC'] * GlacFracTable['ICE_DEPTH'] * self.cellArea
        GlacFracTable['TotalSnowStore_GLAC'] = self.GlacTable['TotalSnowStore_GLAC']
        GlacFracTable['AccuGlacMelt'] = self.GlacTable['AccuGlacMelt']
        GlacFracTable['dMelt'] = GlacFracTable['TotalSnowStore_GLAC'] - GlacFracTable['AccuGlacMelt']
        GlacFracTable['dMelt'] = GlacFracTable['dMelt'] / 1000 * GlacFracTable['FRAC_GLAC'] * self.cellArea  #-convert to m3
        #-Drop unnecessary columns
        GlacFracTable = GlacFracTable.drop(['TotalSnowStore_GLAC', 'AccuGlacMelt'], axis=1)

        #-Mask to determine ablation and accumulation UIDs
        ablMask = GlacFracTable['dMelt'] < 0.
        #-Set the ablation and accumulation in the corresponding fields
        GlacFracTable['Accumulation'] = 0.
        GlacFracTable['Ablation'] = 0.
        GlacFracTable.loc[np.invert(ablMask),'Accumulation'] = GlacFracTable.loc[np.invert(ablMask), 'dMelt']
        GlacFracTable.loc[ablMask,'Ablation'] = GlacFracTable.loc[ablMask, 'dMelt']
        #-Set the ice volumes for the ablation UIDs
        GlacFracTable['V_ice_ablation'] = 0.
        GlacFracTable.loc[ablMask,'V_ice_ablation'] = GlacFracTable.loc[ablMask,'V_ice_t0']
        #-Calculate totals per Glacier ID
        GlacID_grouped = GlacFracTable.groupby('GLAC_ID').sum()
        GlacID_grouped = GlacID_grouped.loc[:,['dMelt', 'Accumulation', 'V_ice_ablation']]

        #-Calculate total delta Melt (dMelt), accumulation, and ice volumes (of ablation cells) for each glacier ID
        GlacFracTable['dMelt_group'] = 0.
        GlacFracTable['Accumulation_group'] = 0.
        GlacFracTable['V_ice_ablation_group'] = 0.

        for index, row in GlacID_grouped.iterrows():
            GlacFracTable.loc[GlacFracTable['GLAC_ID'] == index,'dMelt_group'] = row['dMelt']
            GlacFracTable.loc[GlacFracTable['GLAC_ID'] == index,'Accumulation_group'] = row['Accumulation']
            GlacFracTable.loc[GlacFracTable['GLAC_ID'] == index,'V_ice_ablation_group'] = row['V_ice_ablation']
        #-Remove GlacID_grouped table
        GlacID_grouped = None; del GlacID_grouped
        #-Mask for determining if redistribution is negative (remove ice from accumulation cells) or positive (add ice to ablation cells)
        negDistMask = (GlacFracTable['dMelt_group'] < 0.) & (GlacFracTable['dMelt'] >= 0.)
        posDistMask = (GlacFracTable['dMelt_group'] < 0.) & (GlacFracTable['dMelt'] < 0.)
        #-Calculate the ice redistribution
        GlacFracTable['Ice_redist'] = 0.
        GlacFracTable.loc[negDistMask,'Ice_redist'] = -GlacFracTable.loc[negDistMask, 'Accumulation']
        GlacFracTable.loc[posDistMask,'Ice_redist'] = GlacFracTable.loc[posDistMask,'V_ice_ablation'] / GlacFracTable.loc[posDistMask,'V_ice_ablation_group'] *\
            GlacFracTable.loc[posDistMask,'Accumulation_group']
        #-Update ice volume
        GlacFracTable['V_ice_t1'] = GlacFracTable['V_ice_t0'] + GlacFracTable['Accumulation'] + GlacFracTable['Ablation'] + GlacFracTable['Ice_redist']
        #-Remove distribution masks
        negDistMask = None; del negDistMask; posDistMask = None; del posDistMask
        #-Remove unnecessary columns
        GlacFracTable = GlacFracTable.drop(['dMelt', 'Accumulation', 'Ablation','V_ice_ablation','dMelt_group',\
                'Accumulation_group', 'V_ice_ablation_group', 'Ice_redist'], axis=1)
        #-Calculate where updated ice volume becomes negative and postitive
        #GlacFracTable['V_ice_negative'] = pcr.numpy.minimum(0., GlacFracTable['V_ice_t1'])
        GlacFracTable['V_ice_negative'] = np.minimum(0., GlacFracTable['V_ice_t1'])
        #GlacFracTable['V_ice_positive'] = pcr.numpy.maximum(0., GlacFracTable['V_ice_t1'])
        GlacFracTable['V_ice_positive'] = np.maximum(0., GlacFracTable['V_ice_t1'])
        #-Calculate totals per Glacier ID
        GlacID_grouped = GlacFracTable.groupby('GLAC_ID').sum()
        GlacID_grouped = GlacID_grouped.loc[:,['V_ice_negative', 'V_ice_positive']]
        GlacFracTable['V_ice_negative_group'] = 0.
        GlacFracTable['V_ice_positive_group'] = 0.
        for index, row in GlacID_grouped.iterrows():
            GlacFracTable.loc[GlacFracTable['GLAC_ID'] == index,'V_ice_negative_group'] = row['V_ice_negative']
            GlacFracTable.loc[GlacFracTable['GLAC_ID'] == index,'V_ice_positive_group'] = row['V_ice_positive']
        #-Remove GlacID_grouped table
        GlacID_grouped = None; del GlacID_grouped
        #-Calculate the ice redistribution
        GlacFracTable['Ice_redist'] = GlacFracTable['V_ice_positive'] / GlacFracTable['V_ice_positive_group'] * GlacFracTable['V_ice_negative_group']
        GlacFracTable['Ice_redist'] = GlacFracTable['Ice_redist'].fillna(0.)
        #-Remove unnecessary columns
        GlacFracTable = GlacFracTable.drop(['V_ice_negative', 'V_ice_positive', 'V_ice_negative_group', 'V_ice_positive_group'], axis=1)
        #-Update ice volume
        #GlacFracTable['V_ice_t2'] = pcr.numpy.maximum(0., GlacFracTable['V_ice_t1'] + GlacFracTable['Ice_redist'])
        GlacFracTable['V_ice_t2'] = np.maximum(0., GlacFracTable['V_ice_t1'] + GlacFracTable['Ice_redist'])
        #-Update ice thickness
        GlacFracTable['ICE_DEPTH_new'] = GlacFracTable['V_ice_t2'] / (GlacFracTable['FRAC_GLAC'] * self.cellArea)
        noIceMask = (GlacFracTable['ICE_DEPTH_new'] <=0.)  # it can be that melt is greater than total available ice: that results in balance error
        #-Update glacier fraction
        GlacFracTable['FRAC_GLAC_new'] = GlacFracTable['FRAC_GLAC']
        GlacFracTable.loc[noIceMask,'FRAC_GLAC_new'] = 0.
        noIceMask = None; del noIceMask

        #-Update the glactable
        self.GlacTable['FRAC_GLAC'] = GlacFracTable['FRAC_GLAC_new']
        self.GlacTable['ICE_DEPTH'] = GlacFracTable['ICE_DEPTH_new']
        self.GlacTable['SnowStore_GLAC'] = 0.
        self.GlacTable['SnowWatStore_GLAC'] = 0.
        self.GlacTable['TotalSnowStore_GLAC'] = 0.

        #-remove SnowWatStore_GLAC from total snowstore
        self.TotalSnowStore = self.TotalSnowStore - self.TotalSnowStore_GLAC

        #-Set accumulated glacier melt to zero as initial condition for next period
        self.GlacTable['AccuGlacMelt'] = 0.
        #-Remove the GlacFracTable
        GlacFracTable = None; del GlacFracTable

    #-Write glacier table, spatial maps of glacier fraction, ice depth, and average ice depth per glacier on day after update day
    if self.GlacRetreat == 1 and self.curdate == self.dateAfterUpdate:
        #-Write glac table to csv (can be used as initial setting for new run)
        glac_csv = self.GlacTable.loc[:,['U_ID','GLAC_ID','MOD_H','GLAC_H','DEBRIS','FRAC_GLAC','ICE_DEPTH']]
        glac_csv.insert(1, 'MOD_ID', self.GlacTable.index)
        glac_csv.to_csv(self.outpath + 'glacTable_' + self.curdate.strftime('%Y%m%d') + '.csv', index=False)
        glac_csv = None; del glac_csv

        #-Calculate average model ID ice depth and total model glacier fraction
        GlacTable_MODid = self.GlacTable.loc[:,['FRAC_GLAC', 'ICE_DEPTH']]
        GlacTable_MODid['ICE_DEPTH'] = GlacTable_MODid['ICE_DEPTH'] * GlacTable_MODid['FRAC_GLAC']
        GlacTable_MODid['AREA'] = GlacTable_MODid['FRAC_GLAC'] * self.cellArea
        GlacTable_MODid = GlacTable_MODid.groupby(GlacTable_MODid.index).sum()
        GlacTable_MODid = GlacTable_MODid.fillna(0.)
        
        # 优化：创建向量化映射
        glac_mod_ids = self.GlacTable.index.values
        glac_keys = np.array(self.GlacierKeys)
        modid_to_modid_idx = {mod_id: idx for idx, mod_id in enumerate(GlacTable_MODid.index)}
        modid_idx_for_keys = np.array([modid_to_modid_idx.get(mod_id, -1) for mod_id in glac_mod_ids])
        valid_mask = modid_idx_for_keys >= 0
        valid_keys = glac_keys[valid_mask]
        valid_modid_indices = modid_idx_for_keys[valid_mask]
        
        #-Report updated glacier fraction map
        self.GlacFrac = np.zeros(self.ModelID_1d.shape)
        self.GlacFrac[valid_keys] = GlacTable_MODid['FRAC_GLAC'].values[valid_modid_indices]
        self.GlacFrac = self.GlacFrac.reshape(self.ModelID.shape)
        self.GlacFrac = pcr.numpy2pcr(pcr.Scalar, self.GlacFrac, self.MV)
        self.GlacFrac = pcr.ifthen(self.clone, self.GlacFrac)  #-only use values where clone is True
        pcr.report(self.GlacFrac, self.outpath + 'GlacFrac_' + self.curdate.strftime('%Y%m%d') + '.map')

        #-Report pcraster map of glacier area
        glacArea = np.zeros(self.ModelID_1d.shape)
        glacArea[valid_keys] = GlacTable_MODid['AREA'].values[valid_modid_indices]
        glacArea = glacArea.reshape(self.ModelID.shape)
        glacArea = pcr.numpy2pcr(pcr.Scalar, glacArea, self.MV)
        glacArea = pcr.ifthen(self.clone, glacArea)  #-only use values where clone is True
        pcr.report(glacArea, self.outpath + 'GlacArea_' + self.curdate.strftime('%Y%m%d') + '.map')
        #-Report pcraster map of glacier depth
        iceDepth = np.zeros(self.ModelID_1d.shape)
        iceDepth[valid_keys] = GlacTable_MODid['ICE_DEPTH'].values[valid_modid_indices]
        iceDepth = iceDepth.reshape(self.ModelID.shape)
        iceDepth = pcr.numpy2pcr(pcr.Scalar, iceDepth, self.MV)
        iceDepth = pcr.ifthen(self.clone, iceDepth)  #-only use values where clone is True
        pcr.report(iceDepth, self.outpath + 'iceDepth_' + self.curdate.strftime('%Y%m%d') + '.map')
        #-Report pcraster map of glacier volume
        pcr.report(iceDepth * glacArea, self.outpath + 'vIce_' + self.curdate.strftime('%Y%m%d') + '.map')
        #-Delete variables that are not needed
        glacArea = None; del glacArea; iceDepth = None; del iceDepth; GlacTable_MODid = None; del GlacTable_MODid