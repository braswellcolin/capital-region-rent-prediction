"""Generate every numbered report figure from inputs and fresh evaluation outputs."""
from pathlib import Path
import json
import shutil
import runpy
import io
from contextlib import redirect_stdout
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from workbook_data import inputs

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'

def generate(out):
    figs=out/'figures'; figs.mkdir(exist_ok=True)
    # The small helpers contain the report's plain Matplotlib EDA and CLIP charts.
    for script in ('dataset_figures.py','evaluate_clip_rooms.py','clip_figures.py'):
        # Hide diagnostic tables; errors still appear normally.
        with redirect_stdout(io.StringIO()):
            runpy.run_path(str(ROOT/'src'/script),init_globals={'OUTPUT':figs})
    x,_=inputs()
    map_figure(x,figs)
    diagrams(figs)
    # Compare alpha values while matching the other candidate settings across validation runs.
    tuning=pd.read_csv(out/'tuning.csv')
    tuning['alpha']=tuning.configuration.str.split(' | ',regex=False).str[3].astype(float)
    tuning['matched']=tuning.configuration.str.replace(r' \| (2\.0|8\.0|24\.0) \| ',' | ALPHA | ',regex=True)
    curves=tuning.groupby(['matched','alpha']).inner_MAE.mean().unstack()
    curves.to_csv(out/'alpha_matched_settings.csv')
    fig,ax=plt.subplots(figsize=(8,5))
    for i,(_,row) in enumerate(curves.iterrows()):
        ax.plot(row.index,row,color='lightgray',label='Individual settings' if i==0 else None)
    avg=curves.mean();ax.plot(avg.index,avg,'o-',label='Average')
    for a,v in avg.items():ax.annotate(f'${v:.1f}',(a,v),xytext=(0,8),textcoords='offset points',ha='center')
    ax.set_xscale('log');ax.set_xticks([2,8,24],['2','8','24'])
    ax.set(xlabel='Ridge penalty (alpha)',ylabel='Inner-validation MAE ($/month)',title='Choosing the ridge penalty')
    ax.legend();ax.grid(alpha=.3);fig.tight_layout();fig.savefig(figs/'04_alpha_tuning.png',dpi=250);plt.close(fig)
    # Read freshly measured metrics for the benchmark and final-model plots.
    predictions=pd.read_csv(out/'predictions.csv')
    metrics=pd.read_csv(out/'summary_metrics.csv',index_col=0)
    fig,ax=plt.subplots(figsize=(8,5))
    ax.scatter(x['Area (sq ft)'],x.rent)
    # The displayed line describes the full dataset; the error labels come from held-out evaluation.
    a,b=np.polyfit(x['Area (sq ft)'],x.rent,1);xx=np.array([x['Area (sq ft)'].min(),x['Area (sq ft)'].max()])
    ax.plot(xx,a*xx+b,color='tab:orange',label='Linear trend');ax.legend()
    score=metrics.loc['Area-only linear regression']
    ax.text(.97,.05,f'MAE = ${score.MAE:.0f}/month\n$R^2$ = {score.R2:.2f}',transform=ax.transAxes,ha='right',bbox=dict(facecolor='white',edgecolor='gray'))
    ax.set(xlabel='Living area (sq ft)',ylabel='Listed rent ($/month)',xlim=(0,5000),ylim=(0,6000));ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(figs/'02_area_benchmark.png',dpi=250);plt.close(fig)
    # Use one held-out Property 10 example to show the eight separate estimates and their mean.
    individual=pd.read_csv(out/'individual_predictions.csv')
    sample=individual[individual.seed.eq(42)&individual.property.eq('prop10')].sort_values('model_rank')
    assert len(sample)==8
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.scatter(sample.model_rank,sample.prediction,label='Individual model predictions')
    ax.axhline(sample.prediction.mean(),ls='--',color='tab:orange',label=f'Average prediction: ${sample.prediction.mean():,.0f}')
    ax.axhline(sample.actual.iloc[0],ls=':',color='tab:green',label=f'Listed rent: ${sample.actual.iloc[0]:,.0f}')
    ax.set(xlabel='Kernel ridge model',ylabel='Predicted rent ($/month)',title='Eight rent predictions for Property 10',ylim=(1400,1950),xticks=range(1,9))
    ax.legend(loc='lower right');ax.grid(alpha=.3);fig.tight_layout();fig.savefig(figs/'12_property10_estimates.png',dpi=250);plt.close(fig)
    # Plot one repeat's predictions while labeling performance averaged across all five repeats.
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),sharex=True,sharey=True)
    for ax,method in zip(axes,['Area-only linear regression','Final model']):
        p=predictions[predictions.seed.eq(42)&predictions.method.eq(method)];m=metrics.loc[method]
        ax.scatter(p.actual,p.prediction,s=25,alpha=.7);ax.plot([800,5500],[800,5500],'k--',label='Perfect prediction')
        ax.set(xlim=(800,5500),ylim=(800,5500),title=method,xlabel='Listed rent ($/month)');ax.set_aspect('equal');ax.grid(alpha=.25)
        ax.text(.04,.96,f'Five-repeat results\nMAE = ${m.MAE:.0f}/month\nRMSE = ${m.RMSE:.0f}/month\n$R^2$ = {m.R2:.2f}',transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',edgecolor='gray',alpha=.95))
    axes[0].set_ylabel('Predicted rent ($/month)');axes[1].legend(loc='lower right',fontsize=8)
    fig.suptitle('Predicted rent versus listed rent');fig.text(.5,.02,'Dots: seed 42. Metrics: average of five repeats.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,.94]);fig.savefig(figs/'13_baseline_vs_final.png',dpi=250);plt.close(fig)
    # Show how error changes with training size while the test homes remain the same.
    curve=out/'learning_curve_repeat_mae.csv'
    if curve.exists():
        m=pd.read_csv(curve,index_col=0);m.columns=m.columns.astype(int);sizes=m.columns
        fig,ax=plt.subplots(figsize=(9,5.5))
        for i,(_,r) in enumerate(m.iterrows()):ax.plot(sizes,r,'o-',color='lightgray',label='Individual repeats' if i==0 else None)
        avg=m.mean();ax.plot(sizes,avg,'o-',label='Average MAE')
        ax.plot(1,avg.loc[1],'s',color='tab:orange',label='1 home: fixed settings')
        for n,v in avg.items():ax.annotate(f'${v:.0f}',(n,v),xytext=(5,-20) if n==5 else (0,10),textcoords='offset points',ha='center',fontsize=10)
        ax.set(xticks=sizes,xlabel='Number of training homes',ylabel='Mean absolute error ($/month)',title='Effect of training dataset size on rent prediction')
        ax.tick_params(axis='x',labelrotation=45);ax.grid(alpha=.3);ax.legend();ax.margins(y=.18)
        fig.text(.5,.02,'Same test homes throughout. One home cannot use inner validation.',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.06,1,1]);fig.savefig(figs/'14_training_size.png',dpi=250);plt.close(fig)
    # Preserve the original source image exactly (the sole photograph, not a plot).
    shutil.copy2(DATA/'example_kitchen.jpeg',figs/'09_property10_kitchen.jpeg')
    # Give the helper plots the same numbered filenames used in the report.
    aliases={'Rent histogram.png':'06_rent_histogram.png','Rent by bedrooms.png':'07_rent_by_bedrooms.png',
             'Feature correlations.png':'08_correlations.png','CLIP kitchen room scores.png':'10_clip_room_scores.png',
             'CLIP kitchen appearance.png':'11_clip_appearance.png'}
    for old,new in aliases.items():(figs/old).replace(figs/new)
    inventory=pd.DataFrame({'figure_file':[p.name for p in sorted(figs.glob('*')) if p.suffix in ('.png','.jpeg')]})
    inventory.to_csv(out/'figure_inventory.csv',index=False)

def map_figure(x,figs):
    counties=json.loads((DATA/'counties.json').read_text())
    fig,ax=plt.subplots(figsize=(5,7))
    for feature in counties['features']:
        if feature['properties']['STATE'] not in ('36','50','25','09','42','34'):continue
        g=feature['geometry'];polys=g['coordinates'] if g['type']=='MultiPolygon' else [g['coordinates']]
        for poly in polys:
            xy=np.array(poly[0]);ax.plot(xy[:,0],xy[:,1],color='lightgray',lw=.5)
    # Spread overlapping ZIP locations slightly for visibility; these are approximate property locations.
    rng=np.random.default_rng(42)
    ax.scatter(x.lon+rng.normal(0,.012,len(x)),x.lat+rng.normal(0,.009,len(x)),s=8)
    ax.set(xlim=(x.lon.min()-.18,x.lon.max()+.18),ylim=(x.lat.min()-.15,x.lat.max()+.15),xlabel='Longitude',ylabel='Latitude',title='Rental listings in upstate New York')
    ax.set_aspect(1/np.cos(np.deg2rad(x.lat.mean())))
    fig.text(.5,.02,'150 homes; approximate ZIP locations, spread slightly for visibility.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(figs/'01_listing_map.png',dpi=250);plt.close(fig)

def diagrams(figs):
    fig,ax=plt.subplots(figsize=(10,4));ax.set(xlim=(0,10),ylim=(0,4));ax.axis('off')
    boxes=[(.2,2.8,'Listing photos'),(3.5,2.8,'CLIP neural network\n512 numbers per photo'),(6.8,2.8,'Photo summaries\nEqual-weight and room-weighted'),
           (.2,.6,'Listing details\nand local market data'),(3.5,.6,'8 kernel ridge models\n8 rent predictions'),(6.8,.6,'Average the 8 estimates\nFinal monthly rent')]
    for x,y,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),2.7,.8,boxstyle='round,pad=.05',facecolor='white',edgecolor='gray'));ax.text(x+1.35,y+.4,label,ha='center',va='center',fontsize=10)
    for a,b in [((2.95,3.2),(3.45,3.2)),((6.25,3.2),(6.75,3.2)),((2.95,1),(3.45,1)),((6.25,1),(6.75,1))]:ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->'))
    ax.plot([8.15,8.15,4.85],[2.75,2,2],color='gray');ax.annotate('',xy=(4.85,1.45),xytext=(4.85,2),arrowprops=dict(arrowstyle='->'))
    fig.tight_layout();fig.savefig(figs/'03_model_workflow.png',dpi=250);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));a=np.ones((5,5));np.fill_diagonal(a,0);ax.imshow(a,cmap='Blues_r',vmin=0,vmax=2)
    for i in range(5):
        for j in range(5):ax.text(j,i,'Test' if i==j else 'Train',ha='center',va='center',color='white' if i==j else 'black')
    ax.set_xticks(range(5),[f'Group {j+1}' for j in range(5)]);ax.set_yticks(range(5),[f'Fold {j+1}' for j in range(5)])
    ax.set_title('Five-fold cross validation');fig.tight_layout();fig.savefig(figs/'05_cross_validation.png',dpi=250);plt.close(fig)
