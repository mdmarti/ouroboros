# Converted from notebooks/muscimol_plots.ipynb
# Cells are delimited by "# %%" (jupytext percent format).


# %%
import torch
import os
import glob
from train.train import load_model,save_model
from data.load_data import get_segmented_audio
from data.data_utils import get_loaders
from data.toy_data import gen_stacks
import pickle
import numpy as np
import pandas as pd
from train.eval import eval_model_error
from utils import deriv_approx_dy,deriv_approx_d2y,get_spec
from scipy.interpolate import make_interp_spline
from torchdiffeq import odeint_adjoint

from scipy import signal


import matplotlib.pyplot as plt
import matplotlib as mpl


mpl.rcParams
mpl.rcParams['svg.fonttype']='none'
mpl.rcParams['text.usetex']=False

blue = np.array([1, 33, 105])/255 # audio
shale = np.array([5, 119, 177])/255 # 1st deriv
eno = np.array([51, 152, 152])/255 # 2nd deriv
piedmont = np.array([161, 183, 13])/255 # omega
piedmont2 = np.array([70, 225, 13])/255 # omega
copper = np.array([200, 78, 0])/255 # gamma
copper2 = np.array([200, 140, 0])/255
ironweed= np.array([153, 51, 153])/255 #example 1
magnolia = np.array([29, 99, 99])/255 # example 2
dogwood = np.array([152, 134, 117])/255 # example 3
age_cmap = mpl.colormaps['plasma'] # cmap for plotting learning change

# %%
model_path_master = '/home/mmartinez/servers/pearson/miles/models/ouroboros'
data_path_master = '/home/mmartinez/servers/pearson'
zf_path = os.path.join(data_path_master,'birds/mooney/muscimol/Microdialysis/Muscimol/')
zfs = glob.glob(os.path.join(zf_path, '[b,o,r]*'))
birds = [zf.split('/')[-1] for zf in zfs]
zf_model_paths=[os.path.join(model_path_master,f'musci_4_17_final_{b}') for b in birds]

plot_path = '/home/mmartinez/servers/pearson/miles/ouro_figs'#/fig1'
zf_plot_path = os.path.join(plot_path,'muscimol_plots')
if not os.path.isdir(zf_plot_path):
    os.mkdir(zf_plot_path)

# %%
def get_all_days(bird,datapath,syllable,model,smooth_len = 0.01,padding=0.,dtype='funcs',max_per_day=1000,smoothing=True):

    
    
    assert os.path.isdir(datapath), print(f"datapath ({datapath}) does not exist!")
    seg_all = os.path.join(datapath,'segs') #f'/home/miles/isilon/All_Staff/birds/mooney/muscimol/Microdialysis/Muscimol/{bird}/segs'
    assert os.path.isdir(seg_all), print(f"seg path ({seg_all}) does not exist!")
    days = glob.glob(os.path.join(datapath,'[6-9][0-9]'))
    syl1 = syllable
    #syl2 = 'B'
    day_ns = [int(d.split('/')[-1]) for d in days]
    day_order = np.argsort(day_ns)
    day_ns = [day_ns[o] for o in day_order] # since first CAG day has no data
    days = [days[o] for o in day_order] # since first CAG day has no data
    day_audios = []  
    #model.smooth_len=0.01

    #print(days)
    #print(days)
    omegas,gammas = [],[]
    weights,gs = [],[]
    audios = []
    specs=[]
    ages = []
    #print(day_ns)
    curr_sr = 0
    existing_days = []
    if bird in ['blk445','blk446']:
        tag = 'double_denoised'
    else:
        tag =  'double_denoised'

# %% [markdown]
# # load data and models

# %%
from train.train import load_model,save_model
from scipy.io import wavfile

# %%
.2*sr

# %%
from scipy.interpolate import make_interp_spline

def embed(model,audio_seg,dt,max_len_t=8,interp_len=9000):

    audio_seg = audio_seg[None,:,None]
    
    dadt = deriv_approx_dy(audio_seg)
    audio_seg,dadt = torch.from_numpy(audio_seg).to('cuda').to(torch.float32),torch.from_numpy(dadt).to('cuda').to(torch.float32)
    omega,gamma, *_ = model.get_funcs(audio_seg,dadt,dt=dt,smoothing=True,max_len_t=max_len_t)

    omega, gamma = omega.detach().cpu().numpy().squeeze(),gamma.detach().cpu().numpy().squeeze()

    t = np.linspace(0,1,len(omega))
    t_ax = np.linspace(0,1,interp_len)

    spl_om,spl_gam  = make_interp_spline(t,omega),make_interp_spline(t,gamma)

    return spl_om(t_ax),spl_gam(t_ax)
    
    

def get_audio_embeds(model,audio,onsets,offsets,sr,padding=0.,smooth_len_s = 0.01,max_len_t=8,interp_len=9000):
    
    old_smooth_len = model.smooth_len
    model.smooth_len = smooth_len_s
  
    dt = 1/sr

    smoothing=True

    segs = []
    omegas = []
    gammas = []
    for on, off in zip(onsets,offsets):
        #print('here')
        on = max(0.0, on - padding)
        on_ind, off_ind = int(round(on * sr)), int(round(off * sr))
        segs.append(audio[on_ind:off_ind])
        omega,gamma, *_ = embed(model,segs[-1],dt,max_len_t,interp_len)
        #print(omega.shape,gamma.shape)
        omegas.append(omega)
        gammas.append(gamma)
                
    model.smooth_len = old_smooth_len
    #print('done gathering')
    #print(len(segs),len(omegas),len(gammas))
    return segs,omegas,gammas

# %%
musci_days = [85,85,85,80,83]

# %%
from tqdm import tqdm
audio_subpath = 'double_denoised'
audio_tag = '_cleaned.wav'


for model_path,data_path,bird,m_day in zip(zf_model_paths,zfs,birds,musci_days):

    print(bird)
    syll_mats = glob.glob(os.path.join(data_path,'*.csv'))
    sylls = [d.split('/')[-1].split('_')[1].split('syll')[1] for d in syll_mats]

    embed_seg_data_path = os.path.join(model_path,'embed_seg_data.pkl')
    

    zf_res = os.path.join(model_path,'cv_errs.csv')
    mses = pd.read_csv(zf_res)
    best_test = np.argmax(mses['test MSE'].to_numpy())
    #print(best_test)
    best_lambda = np.round(mses.lambdas.iloc[best_test],8)
    #print(best_lambda)
    best_zf_model_path = glob.glob(os.path.join(model_path, f'kernelborous_poly_end_to_end_lambda_{str(best_lambda)}*'))[0]
    #print(best_zf_model_path)
    zf_model,zf_opt,zf_sched,epoch = load_model(best_zf_model_path)

    for syl_data, syl in zip(syll_mats,sylls):
            
        embed_seg_data_path = os.path.join(model_path,f'embed_seg_data_{bird}_{syl}.pkl')

        if os.path.isfile(embed_seg_data_path):
            continue

        syl_df = pd.read_csv(syl_data)
                
        days = syl_df['dph'].transform(lambda x: int(x.split(' ')[0]))
        unique_days = np.unique(days)

        syl_dict = {'muscimol_day': m_day}
        
        for day in unique_days:
            print(f"processing day {day}")
            syl_dict[str(day)] = {'omegas':[],
                                 'gammas':[],
                                 'pas':[],
                                 'ages':[]}
            day_df = syl_df.loc[days == day,:]
            onsets= day_df['onsetInFile'].transform(lambda x: float(x.split(' ')[0]))
            offsets = day_df['offsetInFile'].transform(lambda x: float(x.split(' ')[0]))
            ages = day_df['age'].transform(lambda x: float(x.split(' ')[0]))
            pred_ages = day_df['predictedAge']

            files = day_df['file'].transform(lambda x: os.path.join(data_path,str(day),audio_subpath,x.split('.wav')[0] + audio_tag))
            fns = np.unique(files)
            for f in tqdm(fns,total = len(fns)) :
                if not os.path.isfile(f):continue
                file_inds = files == f
                sr,aud = wavfile.read(f)
                ons,offs = onsets.loc[file_inds],offsets.loc[file_inds]
                #print('gathering')
                #print(len(
                segs,omegas,gammas = get_audio_embeds(zf_model,aud,
                                                      ons,
                                                      offs,sr,
                                                      padding=0.1,
                                                      smooth_len_s = 0.01,
                                                      max_len_t=8)
                #print(len(segs),len(omegas),len(gammas))
                pa = pred_ages.loc[file_inds].to_list()
                
                age = ages.loc[file_inds].to_list()
                
                assert len(omegas) == len(age),print(len(omegas),len(age),len(pa))
                
                syl_dict[str(day)]['pas'] += pa
                syl_dict[str(day)]['ages'] += age
                syl_dict[str(day)]['omegas'] += omegas
                syl_dict[str(day)]['gammas'] += gammas
        with open(embed_seg_data_path,'wb') as f:
            pickle.dump(syl_dict,f)
        
                
        
        
        #assert False

# %%
def ema(data,start = None,alpha=0.1):
    if start is None:
        ema_data = [np.zeros((data.shape[1],))]
    else:
        ema_data = [start]
    #ema_start =
    for d in data:
        ema_data.append(alpha*d + (1 - alpha)*ema_data[-1])

    return np.stack(ema_data[1:],axis=0)

# %%
for model_path,data_path,bird,m_day in zip(zf_model_paths,zfs,birds,musci_days):

    print(bird)
    syll_mats = glob.glob(os.path.join(data_path,'*.csv'))
    sylls = [d.split('/')[-1].split('_')[1].split('syll')[1] for d in syll_mats]

    for syl_data, syl in zip(syll_mats,sylls):
            
        data_path = os.path.join(model_path,f'embed_seg_data_{bird}_{syl}.pkl')

        muscimol_plot(data_path,zf_plot_path,bird,save=True)

# %%
muscimol_plot(embed_seg_data_path,zf_plot_path,bird,save=True)

# %%
saline_diffs,musci_diffs = [],[]
for model_path,data_path,bird,m_day in zip(zf_model_paths,zfs,birds,musci_days):

    print(bird)
    syll_mats = glob.glob(os.path.join(data_path,'*.csv'))
    sylls = [d.split('/')[-1].split('_')[1].split('syll')[1] for d in syll_mats]

    for syl_data, syl in zip(syll_mats,sylls):
            
        data_path = os.path.join(model_path,f'embed_seg_data_{bird}_{syl}.pkl')

        saline_diff,musci_diff = muscimol_plot_pa(data_path,zf_plot_path,bird,save=False)

        saline_diffs.append(saline_diff)
        musci_diffs.append(musci_diff)

# %%
saline_diffs_stack = np.stack(saline_diffs,axis=0)
musci_diffs_stack = np.stack(musci_diffs,axis=0)
ax = plt.gca()

ax.plot([1,2],[saline_diffs_stack,musci_diffs_stack])
plt.show()
plt.close()

# %%
#   %matplotlib inline

def muscimol_plot_pa(data_loc,plot_loc,bird,save=True):

    assert os.path.isfile(data_loc)

    print(f'loading data from {data_loc}....')
    with open(data_loc,'rb') as f:
        syl_dict = pickle.load(f)
    print("Done!")

    plot_name=os.path.join(plot_loc,f'muscimol_syllables_{bird}_pas.svg')
  
    cmap = age_cmap
    norm = mpl.colors.Normalize(vmin=8.,vmax=22.)
    sm = mpl.cm.ScalarMappable(cmap=cmap,norm=norm)
    n_days = len(syl_dict.keys()) - 1
    fig,all_axs = plt.subplots(nrows=2,ncols=3,figsize=(5.5*2 + 3,8),width_ratios=[5,5,3])
    musci_day = syl_dict['muscimol_day']
    pa_ax = all_axs[0,-1]
    diff_ax = all_axs[1,-1]
    count = 0
    t_ax = np.linspace(0,1,9000)
    start_omega,start_gamma = None,None
    
    ylim_om,ylim_gam=[0,0],[0,0]
    
    def get_new_lims(old_lims,new_lims):
    
        old_lims[0] = min(old_lims[0],new_lims[0])
        old_lims[1] = max(old_lims[1],new_lims[1])
        return old_lims
        
    
    for d in syl_dict.keys():
    
        #print(d)
        
        if 'muscimol' in d: continue
        print(d)
        day = int(d)
        if 0 <= musci_day - day <= 1:
            axs = all_axs[:,count]
            d_data = syl_dict[d]
            omegas,gammas = np.stack(d_data['omegas']),np.stack(d_data['gammas'])
            ages,pas = d_data['ages'],d_data['pas']
            first_50_mean =np.nanmean(ages[:50])
            last_50_mean = np.nanmean(ages[-50:])
            first_50_mean_pa,last_50_mean_pa = np.nanmean(pas[:50]),np.nanmean(pas[-50:])
            #print(omegas.shape)
            
            first_50_om,first_50_gam = np.nanmean(omegas[:50,:],axis=0),np.nanmean(gammas[:50,:],axis=0)
            last_50_om,last_50_gam = np.nanmean(omegas[-50:,:],axis=0),np.nanmean(gammas[-50:,:],axis=0)
            #ema_omegas,ema_gammas = ema(omegas,start=start_omega,alpha=0.1),ema(gammas,start=start_gamma,alpha=0.1)
            #start_omega = ema_omegas[-1]
            #start_gamma = ema_gammas[-1]
        
            axs[0].plot(t,first_50_om,color=cmap(norm((first_50_mean-day)*24)),alpha=1)
            axs[0].plot(t,last_50_om,color=cmap(norm((last_50_mean-day)*24)),alpha=1)
            axs[1].plot(t,first_50_gam,color=cmap(norm((first_50_mean-day)*24)),alpha=1)
            axs[1].plot(t,last_50_gam,color=cmap(norm((last_50_mean-day)*24)),alpha=1)
            
            omyl = axs[0].get_ylim()
            gamyl = axs[1].get_ylim()
        
            ylim_om = get_new_lims(ylim_om,omyl)
            ylim_gam = get_new_lims(ylim_gam,gamyl)
            if day != musci_day:
                saline_diff = last_50_mean_pa - first_50_mean_pa
                saline_diff_om = np.linalg.norm(last_50_om - first_50_om)/len(last_50_om)
                saline_diff_gam = np.linalg.norm(last_50_gam - first_50_gam)/len(last_50_gam)
            else:
                musci_diff = last_50_mean_pa - first_50_mean_pa
                musci_diff_om = np.linalg.norm(last_50_om - first_50_om)/len(last_50_om)
                musci_diff_gam = np.linalg.norm(last_50_gam - first_50_gam)/len(last_50_gam)
            
            for ax in axs:
                ax.spines[['right','top']].set_visible(False)
                ax.set_xlim((0,1))
        
            axs[0].set_ylabel("Omega")
            axs[1].set_ylabel("Gamma")
            axs[1].set_xlabel("Time in syl")
            axs[0].set_title(d,color='r' if day == musci_day else 'k')
        
            count +=1 

    pa_ax.plot([1,2],[saline_diff,musci_diff],color='k')
    pa_ax.set_xticks([1,2])
    pa_ax.set_xticklabels(['Saline', 'Muscimol'],rotation=45)
    diff_ax.plot([1,2],[saline_diff_om + saline_diff_gam,musci_diff_om + musci_diff_gam],color='k')
    diff_ax.set_xticks([1,2])
    diff_ax.set_xticklabels(['Saline', 'Muscimol'],rotation=45)
    
        
    for ax in all_axs[0,:-1]:
        ax.set_ylim(ylim_om)
    for ax in all_axs[1,:-1]:
        ax.set_ylim(ylim_gam)
    cb=plt.colorbar(sm,ax=all_axs[:,-1])
    cb.set_label("Time of day (hrs)",labelpad=20,rotation=270)
    if save:
        plt.savefig(plot_name,transparent=True)
    plt.show()
    plt.close()
    return saline_diff_om + saline_diff_gam,musci_diff_om + musci_diff_gam

# %%
#   %matplotlib inline

def muscimol_plot(data_loc,plot_loc,bird,save=True):

    assert os.path.isfile(data_loc)

    print(f'loading data from {data_loc}....')
    with open(data_loc,'rb') as f:
        syl_dict = pickle.load(f)
    print("Done!")

    plot_name=os.path.join(plot_loc,f'muscimol_syllables_{bird}_ema.svg')
  
    cmap = age_cmap
    norm = mpl.colors.Normalize(vmin=8.,vmax=22.)
    sm = mpl.cm.ScalarMappable(cmap=cmap,norm=norm)
    n_days = len(syl_dict.keys()) - 1
    fig,all_axs = plt.subplots(nrows=2,ncols=n_days,figsize=(5.5*n_days,8))
    musci_day = syl_dict['muscimol_day']
    count = 0
    t_ax = np.linspace(0,1,9000)
    start_omega,start_gamma = None,None
    
    ylim_om,ylim_gam=[0,0],[0,0]
    
    def get_new_lims(old_lims,new_lims):
    
        old_lims[0] = min(old_lims[0],new_lims[0])
        old_lims[1] = max(old_lims[1],new_lims[1])
        return old_lims
        
    
    for d in syl_dict.keys():
    
        #print(d)
        
        if 'muscimol' in d: continue
        print(d)
        day = int(d)
        axs = all_axs[:,count]
        d_data = syl_dict[d]
        omegas,gammas = np.stack(d_data['omegas']),np.stack(d_data['gammas'])
        ages,pas = d_data['ages'],d_data['pas']
        #print(np.amax(ages),np.amin(ages))
        #print(len(omegas),len(gammas),len(ages),len(pas))
        #print(len(omegas[0]))
        ema_omegas,ema_gammas = ema(omegas,start=start_omega,alpha=0.1),ema(gammas,start=start_gamma,alpha=0.1)
        start_omega = ema_omegas[-1]
        start_gamma = ema_gammas[-1]
    
        
        for o,g,a,p in zip(ema_omegas,ema_gammas,ages,pas):
        #    t= np.linspace(0,1,len(o))
        #    #print((a - day)*24)
        #    #assert False
            axs[0].plot(t,o,color=cmap(norm((a-day)*24)),alpha=0.05)
            axs[1].plot(t,g,color=cmap(norm((a-day)*24)),alpha=0.05)
        #print((a-day)*24)
        omyl = axs[0].get_ylim()
        gamyl = axs[1].get_ylim()
    
        ylim_om = get_new_lims(ylim_om,omyl)
        ylim_gam = get_new_lims(ylim_gam,gamyl)
        
        for ax in axs:
            ax.spines[['right','top']].set_visible(False)
            ax.set_xlim((0,1))
    
        axs[0].set_ylabel("Omega")
        axs[1].set_ylabel("Gamma")
        axs[1].set_xlabel("Time in syl")
        axs[0].set_title(d,color='r' if day == musci_day else 'k')
    
        count +=1 
    
    for ax in all_axs[0,:]:
        ax.set_ylim(ylim_om)
    for ax in all_axs[1,:]:
        ax.set_ylim(ylim_gam)
    cb=plt.colorbar(sm,ax=all_axs[:,-1])
    cb.set_label("Time of day (hrs)",labelpad=20,rotation=270)
    if save:
        plt.savefig(plot_name,transparent=True)
    plt.show()
    plt.close()

# %%
# %matplotlib inline
cmap = age_cmap
norm = mpl.colors.Normalize(vmin=8.,vmax=22.)
sm = mpl.cm.ScalarMappable(cmap=cmap,norm=norm)
n_days = len(syl_dict.keys()) - 1
fig,all_axs = plt.subplots(nrows=2,ncols=n_days,figsize=(5.5*n_days,8))
musci_day = syl_dict['muscimol_day']
count = 0
t_ax = np.linspace(0,1,9000)
start_omega,start_gamma = None,None

ylim_om,ylim_gam=[0,0],[0,0]

def get_new_lims(old_lims,new_lims):

    old_lims[0] = min(old_lims[0],new_lims[0])
    old_lims[1] = max(old_lims[1],new_lims[1])
    return old_lims
    

for d in syl_dict.keys():

    #print(d)
    
    if 'muscimol' in d: continue
    print(d)
    day = int(d)
    axs = all_axs[:,count]
    d_data = syl_dict[d]
    omegas,gammas = np.stack(d_data['omegas']),np.stack(d_data['gammas'])
    ages,pas = d_data['ages'],d_data['pas']
    #print(np.amax(ages),np.amin(ages))
    #print(len(omegas),len(gammas),len(ages),len(pas))
    #print(len(omegas[0]))
    ema_omegas,ema_gammas = ema(omegas,start=start_omega,alpha=0.1),ema(gammas,start=start_gamma,alpha=0.1)
    start_omega = ema_omegas[-1]
    start_gamma = ema_gammas[-1]

    
    for o,g,a,p in zip(ema_omegas,ema_gammas,ages,pas):
    #    t= np.linspace(0,1,len(o))
    #    #print((a - day)*24)
    #    #assert False
        axs[0].plot(t,o,color=cmap(norm((a-day)*24)),alpha=0.05)
        axs[1].plot(t,g,color=cmap(norm((a-day)*24)),alpha=0.05)
    #print((a-day)*24)
    omyl = axs[0].get_ylim()
    gamyl = axs[1].get_ylim()

    ylim_om = get_new_lims(ylim_om,omyl)
    ylim_gam = get_new_lims(ylim_gam,gamyl)
    
    for ax in axs:
        ax.spines[['right','top']].set_visible(False)
        ax.set_xlim((0,1))

    axs[0].set_ylabel("Omega")
    axs[1].set_ylabel("Gamma")
    axs[1].set_xlabel("Time in syl")
    axs[0].set_title(d,color='r' if day == musci_day else 'k')

    count +=1 

for ax in all_axs[0,:]:
    ax.set_ylim(ylim_om)
for ax in all_axs[1,:]:
    ax.set_ylim(ylim_gam)
cb=plt.colorbar(sm,ax=all_axs[:,-1])
cb.set_label("Time of day (hrs)",labelpad=20,rotation=270)
plt.show()
plt.close()

# %%
# %matplotlib inline
cmap = age_cmap
norm = mpl.colors.Normalize(vmin=8.,vmax=22.)
sm = mpl.cm.ScalarMappable(cmap=cmap,norm=norm)
n_days = len(syl_dict.keys()) - 1
#fig,all_axs = plt.subplots(nrows=2,ncols=n_days,figsize=(5.5*n_days,8))
musci_day = syl_dict['muscimol_day']
count = 0
t_ax = np.linspace(0,1,9000)
start_omega,start_gamma = None,None
start
for d in syl_dict.keys():

    #print(d)
    
    if 'muscimol' in d: continue
    print(d)
    day = int(d)
    fig,axs = plt.subplots(nrows=2,ncols=4)
    
    d_data = syl_dict[d]
    omegas,gammas = np.stack(d_data['omegas']),np.stack(d_data['gammas'])
    ages,pas = d_data['ages'],d_data['pas']
    #print(np.amax(ages),np.amin(ages))
    #print(len(omegas),len(gammas),len(ages),len(pas))
    #print(len(omegas[0]))
    ema_omegas,ema_gammas = ema(omegas,start=start_omega,alpha=0.1),ema(gammas,start=start_gamma,alpha=0.1)
    start_omega = ema_omegas[-1]
    start_gamma = ema_gammas[-1]

    
    for o,g,a,p in zip(ema_omegas,ema_gammas,ages,pas):
    #    t= np.linspace(0,1,len(o))
    #    #print((a - day)*24)
    #    #assert False
        axs[0].plot(t,o,color=cmap(norm((a-day)*24)),alpha=0.05)
        axs[1].plot(t,g,color=cmap(norm((a-day)*24)),alpha=0.05)
    #print((a-day)*24)
    for ax in axs:
        ax.spines[['right','top']].set_visible(False)
        ax.set_xlim((0,1))

    axs[0].set_ylabel("Omega")
    axs[1].set_ylabel("Gamma")
    axs[1].set_xlabel("Time in syl")
    axs[0].set_title(d,color='r' if day == musci_day else 'k')

    count +=1 
cb=plt.colorbar(sm,ax=all_axs[:,-1])
cb.set_label("Time of day (hrs)",labelpad=20,rotation=270)
plt.show()
plt.close()
