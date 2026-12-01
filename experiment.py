# %% [markdown]
# # Состав каналов давления и бинарная классификация клапана
# Исследовательский эксперимент, 18.10.2026. Прочитайте Protocol.md до запуска.
# Метрики ниже вычисляются кодом. Данные стенда предоставлены ZeMA / UCI,
# DOI 10.24432/C5CW21 и 10.5281/zenodo.1323611; CC BY 4.0 (по UCI).
# Это повторный анализ опубликованных измерений, не новый физический опыт.

# %%
from pathlib import Path
import sys, os, json, hashlib, zipfile, urllib.request, shutil, platform, time, warnings
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score, confusion_matrix
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits, threadpool_info

ROOT = Path.cwd()
DATA = ROOT / 'data'
RAW = DATA / 'raw'
OUT = ROOT / 'output'
for directory in (DATA, RAW, OUT):
    directory.mkdir(parents=True, exist_ok=True)
SEED = 42
np.random.seed(SEED)
CONFIG = dict(seed=SEED, n_splits=5, purge_cycles=5, stable_flag=0,
              feature_statistics=['mean', 'std_ddof0'], samples_per_cycle=6000,
              sensor_sets={'S1':['PS1'], 'S2':['PS1','PS2'], 'S3':['PS1','PS2','PS3']},
              lr=dict(C=1.0, solver='lbfgs', max_iter=2000, tol=1e-4,
                      class_weight='balanced', random_state=SEED),
              rf=dict(n_estimators=200, max_depth=None, min_samples_leaf=1,
                      max_features='sqrt', class_weight='balanced', random_state=SEED, n_jobs=1),
              prediction_repeats=30, ordered_fraction=0.8)
def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for block in iter(lambda:f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

# %% [markdown]
# ## Получение и проверка исходного архива
# MD5 ниже опубликован в карточке Zenodo. CRC дополнительно проверяет каждую
# запись ZIP. При неполной загрузке эксперимент останавливается, а не использует
# частично прочитанные циклы. Файлы извлекаются заново из проверенного архива.

# %%
ARCHIVE = DATA / 'uci_hydraulic.zip'
EXPECTED_MD5 = 'ac0b28f34686660219c4e43417053f9e'
URLS = [
 'https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip?download=1',
 'https://zenodo.org/records/1323611/files/data.zip?download=1'
]
download_log = []
if not ARCHIVE.exists() or digest(ARCHIVE, 'md5') != EXPECTED_MD5:
    for url in URLS:
        part = ARCHIVE.with_suffix('.part')
        try:
            with urllib.request.urlopen(url, timeout=120) as r, part.open('wb') as f:
                shutil.copyfileobj(r, f, length=1048576)
            if digest(part, 'md5') != EXPECTED_MD5:
                raise ValueError('Контрольная сумма архива не совпала')
            part.replace(ARCHIVE)
            download_log.append({'url':url, 'status':'ok'})
            break
        except Exception as e:
            download_log.append({'url':url, 'status':repr(e)})
            part.unlink(missing_ok=True)
    else:
        raise RuntimeError(download_log)
assert digest(ARCHIVE, 'md5') == EXPECTED_MD5
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None
    archive_entries = z.namelist()
    required = ['profile.txt','description.txt','documentation.txt'] + [f'PS{j}.txt' for j in range(1,7)]
    for name in required:
        assert name in archive_entries
        z.extract(name, RAW)
source_manifest = {'sources':URLS, 'archive_bytes':ARCHIVE.stat().st_size,
                   'archive_md5':digest(ARCHIVE,'md5'), 'archive_sha256':digest(ARCHIVE),
                   'files_sha256':{n:digest(RAW/n) for n in required},
                   'download_log':download_log, 'license':'CC BY 4.0, UCI dataset page',
                   'dataset_doi':'10.24432/C5CW21', 'zenodo_doi':'10.5281/zenodo.1323611'}
(OUT/'source_manifest.json').write_text(json.dumps(source_manifest,indent=2),encoding='utf-8')
print('ZIP: проверен, байт:', source_manifest['archive_bytes'])
print('MD5:',source_manifest['archive_md5'])

# %% [markdown]
# ## Метки, флаг условий и полные циклы
# Нумерация cycle_id начинается с 1 и соответствует строке исходного файла.
# stable_flag=0 означает установившиеся условия по документации. Флаг 1 не
# является меткой неисправности клапана. Целевой класс 1 — только объединение
# трёх указанных состояний 90, 80, 73, а не всех возможных неисправностей.

# %%
metadata = pd.read_csv(RAW/'profile.txt', sep='\t', header=None,
                      names=['cooler','valve','pump','accumulator','stable_flag'])
assert metadata.shape == (2205,5)
assert not metadata.isna().any().any()
assert set(metadata.valve.unique()) == {100,90,80,73}
assert set(metadata.stable_flag.unique()) == {0,1}
metadata.insert(0,'cycle_id',np.arange(1,len(metadata)+1))
metadata['y'] = (metadata.valve != 100).astype(int)
state_cols = ['cooler','valve','pump','accumulator']
metadata['run_id'] = metadata[state_cols].ne(metadata[state_cols].shift()).any(axis=1).cumsum()-1
metadata['included'] = metadata.stable_flag.eq(CONFIG['stable_flag'])
metadata.to_csv(OUT/'cycle_metadata.csv',index=False)
class_counts = pd.crosstab(metadata.stable_flag, metadata.valve)
class_counts.to_csv(OUT/'class_distribution.csv')
print(class_counts.to_string())
print('Число серий:',metadata.run_id.nunique())
print('Основная популяция:',metadata.loc[metadata.included,'y'].value_counts().sort_index().to_dict())

# %% [markdown]
# ## Признаки
# Для T отсчётов: m_ij = sum_t x_ijt / T;
# s_ij = sqrt(sum_t (x_ijt - m_ij)^2 / T), ddof=0.
# Это описательное стандартное отклонение полного цикла. Делитель T−1 здесь
# не нужен: оценивание дисперсии независимой случайной генеральной совокупности
# не заявляется. Признаки каждого цикла вычисляются независимо от остальных.

# %%
features = pd.DataFrame({'cycle_id':metadata.cycle_id})
sensor_audit = []
for j in range(1,7):
    name = f'PS{j}'
    values = np.loadtxt(RAW/f'{name}.txt',dtype=np.float64,delimiter='\t')
    assert values.shape == (2205,6000), (name,values.shape)
    assert np.isfinite(values).all(), name
    sensor_audit.append({'sensor':name,'cycles':values.shape[0], 'samples_per_cycle':values.shape[1],
                         'nonfinite':int((~np.isfinite(values)).sum()),
                         'min_bar':float(values.min()),'max_bar':float(values.max())})
    if j<=3:
        features[name+'_mean'] = values.mean(axis=1)
        features[name+'_std'] = values.std(axis=1,ddof=0)
    del values
features.to_csv(DATA/'Features.csv',index=False,float_format='%.17g')
pd.DataFrame(sensor_audit).to_csv(OUT/'sensor_audit.csv',index=False)
feature_cols = [c for c in features if c!='cycle_id']
assert len(feature_cols)==6 and not set(feature_cols)&set(metadata.columns)
lag1 = {c:float(features[c].autocorr(lag=1)) for c in feature_cols}
audit = dict(total_cycles=len(metadata), included_cycles=int(metadata.included.sum()),
             excluded_cycles=int((~metadata.included).sum()),
             original_valve_counts={str(k):int(v) for k,v in metadata.valve.value_counts().items()},
             stable_binary_counts={str(k):int(v) for k,v in metadata.loc[metadata.included,'y'].value_counts().items()},
             all_runs=int(metadata.run_id.nunique()), stable_runs=int(metadata.loc[metadata.included,'run_id'].nunique()),
             feature_lag1_correlations=lag1, feature_exact_duplicate_rows=int(features[feature_cols].duplicated().sum()),
             stable_flag1_only_normal=bool(metadata.loc[metadata.stable_flag.eq(1),'y'].eq(0).all()),
             time_metadata='Cycle row order only; no timestamps or independent run sessions supplied',
             sensor_audit=sensor_audit)
(OUT/'Data_Audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
print(pd.DataFrame(sensor_audit).to_string(index=False))
print('Корреляции соседних циклов (описательная диагностика):',lag1)

# %% [markdown]
# ## Фиксация разбиений до обучения
# Непрерывные серии одинаковых четырёх состояний не пересекают train/test.
# Дополнительно удаляются ближайшие 5 циклов из обучения. Такая схема уменьшает
# попадание соседних повторов в разные выборки, но не доказывает независимость.
# Вспомогательная ordered_holdout — проверка конца последовательности.
# Она не является внешним временным тестом и не используется для настройки.

# %%
ids = np.flatnonzero(metadata.included.to_numpy())
y = metadata.y.to_numpy()
groups = metadata.run_id.to_numpy()
split_definitions=[]
split_rows=[]
split_audit=[]
splitter=StratifiedGroupKFold(n_splits=CONFIG['n_splits'],shuffle=True,random_state=SEED)
for fold,(a,b) in enumerate(splitter.split(np.zeros((len(ids),1)),y[ids],groups[ids]),1):
    train0,test=ids[a],ids[b]
    near=np.min(np.abs(train0[:,None]-test[None,:]),axis=1)<=CONFIG['purge_cycles']
    train=train0[~near]
    split_definitions.append(('group_cv',fold,train,test))
cut=int(CONFIG['ordered_fraction']*len(metadata))
boundary=np.flatnonzero(groups==groups[cut])[0]
train=ids[ids<boundary-CONFIG['purge_cycles']]
test=ids[ids>=boundary]
if len(np.unique(y[train]))==2 and len(np.unique(y[test]))==2:
    split_definitions.append(('ordered_holdout',1,train,test))
else:
    raise ValueError('Ordered holdout does not contain both classes; no scores should be produced.')
for protocol,fold,train,test in split_definitions:
    assert not np.intersect1d(train,test).size
    assert not np.intersect1d(groups[train],groups[test]).size
    assert np.min(np.abs(train[:,None]-test[None,:]))>CONFIG['purge_cycles']
    assert len(np.unique(y[train]))==2 and len(np.unique(y[test]))==2
    for role,indices in [('train',train),('test',test)]:
        split_rows.extend(dict(protocol=protocol,fold=fold,role=role,cycle_id=int(i+1),run_id=int(groups[i])) for i in indices)
    split_audit.append(dict(protocol=protocol,fold=fold,n_train=len(train),n_test=len(test),
                            train_0=int((y[train]==0).sum()),train_1=int((y[train]==1).sum()),
                            test_0=int((y[test]==0).sum()),test_1=int((y[test]==1).sum()),
                            min_cycle_gap=int(np.min(np.abs(train[:,None]-test[None,:]))),
                            train_cooler_counts=metadata.iloc[train].cooler.value_counts().to_dict(),
                            test_cooler_counts=metadata.iloc[test].cooler.value_counts().to_dict()))
pd.DataFrame(split_rows).to_csv(OUT/'Split_Manifest.csv',index=False)
pd.DataFrame(split_audit).to_csv(OUT/'Split_Audit.csv',index=False)
CONFIG['ordered_test_first_cycle']=int(boundary+1)
CONFIG['protocol_sha256']=digest(ROOT/'Protocol.md') if (ROOT/'Protocol.md').exists() else None
CONFIG['split_manifest_sha256']=digest(OUT/'Split_Manifest.csv')
CONFIG['locked_before_model_fit_utc']=datetime.now(timezone.utc).isoformat()
(OUT/'experiment_config.json').write_text(json.dumps(CONFIG,indent=2,ensure_ascii=False),encoding='utf-8')
print(pd.DataFrame(split_audit)[['protocol','fold','n_train','n_test','train_0','train_1','test_0','test_1','min_cycle_gap']].to_string(index=False))

# %% [markdown]
# ## Обучение и оценка
# Основная модель — логистическая регрессия. Масштабирование обучается только
# внутри train. Контрольный Random Forest использует те же разделения.
# Все параметры зафиксированы, поиска гиперпараметров нет. Метрика macro-F1 —
# среднее F1 для двух классов. Матрица ошибок: строки — факт, столбцы — прогноз,
# порядок классов [0,1], поэтому [[TN,FP],[FN,TP]].

# %%
def build_model(name):
    if name=='LogisticRegression':
        return Pipeline([('scale',StandardScaler()),('model',LogisticRegression(**CONFIG['lr']))])
    if name=='RandomForest':
        return RandomForestClassifier(**CONFIG['rf'])
    raise ValueError(name)

def metric_dict(truth,pred):
    tn,fp,fn,tp=confusion_matrix(truth,pred,labels=[0,1]).ravel()
    return dict(macro_f1=float(f1_score(truth,pred,labels=[0,1],average='macro',zero_division=0)),
                recall_fault=float(recall_score(truth,pred,pos_label=1,zero_division=0)),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

fold_results=[]
prediction_rows=[]
warning_rows=[]
model_params={}
with threadpool_limits(limits=1):
    for protocol,fold,train,test in split_definitions:
        for model_name in ['LogisticRegression','RandomForest']:
            for set_name,sensors in CONFIG['sensor_sets'].items():
                cols=[sensor+'_'+stat for sensor in sensors for stat in ['mean','std']]
                X_train=features.iloc[train][cols].to_numpy()
                X_test=features.iloc[test][cols].to_numpy()
                model=build_model(model_name)
                model_params[model_name]={k:str(v) if not isinstance(v,(str,int,float,bool,type(None))) else v
                                          for k,v in model.get_params(deep=True).items()}
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    start=time.perf_counter()
                    model.fit(X_train,y[train])
                    fit_seconds=time.perf_counter()-start
                for w in caught:
                    warning_rows.append(dict(protocol=protocol,fold=fold,model=model_name,sensor_set=set_name,
                                             category=w.category.__name__,message=str(w.message)))
                    if issubclass(w.category,ConvergenceWarning):
                        raise RuntimeError('Модель не сошлась; результаты не должны интерпретироваться без проверки.')
                pred=model.predict(X_test)
                probability=model.predict_proba(X_test)[:,1]
                durations=[]
                for repeat in range(CONFIG['prediction_repeats']):
                    start=time.perf_counter();again=model.predict(X_test)
                    durations.append(time.perf_counter()-start)
                assert np.array_equal(pred,again)
                row=dict(protocol=protocol,fold=fold,model=model_name,sensor_set=set_name,
                         sensors='+'.join(sensors),n_features=len(cols),n_train=len(train),n_test=len(test),
                         fit_seconds=fit_seconds,predict_us_per_cycle=float(np.median(durations)*1e6/len(test)))
                row.update(metric_dict(y[test],pred));fold_results.append(row)
                prediction_rows.extend(dict(protocol=protocol,fold=fold,model=model_name,sensor_set=set_name,
                                             cycle_id=int(i+1),y_true=int(y[i]),y_pred=int(p),probability_1=float(prob))
                                       for i,p,prob in zip(test,pred,probability))
fold_df=pd.DataFrame(fold_results)
predictions=pd.DataFrame(prediction_rows)
fold_df.to_csv(OUT/'Fold_Results.csv',index=False,float_format='%.17g')
predictions.to_csv(OUT/'Predictions.csv',index=False,float_format='%.17g')
(OUT/'warnings.json').write_text(json.dumps(warning_rows,indent=2),encoding='utf-8')
(OUT/'model_parameters.json').write_text(json.dumps(model_params,indent=2),encoding='utf-8')
print('Выполнено обучений:',len(fold_df),'Предупреждений:',len(warning_rows))

# %% [markdown]
# ## Итоговые показатели
# group_cv: показатели вычислены по объединению внеобучающих предсказаний,
# каждый из 1449 циклов представлен один раз. fold_f1_sd — разброс пяти оценок,
# не доверительный интервал. ordered_holdout содержит отдельные 409 циклов.
# Эти два протокола используют пересекающийся набор данных; оценки не независимы.

# %%
summary=[]
for (protocol,model_name,set_name),p in predictions.groupby(['protocol','model','sensor_set'],sort=False):
    assert not p.cycle_id.duplicated().any()
    if protocol=='group_cv':
        assert set(p.cycle_id)==set(metadata.loc[metadata.included,'cycle_id'])
    fs=fold_df[(fold_df.protocol==protocol)&(fold_df.model==model_name)&(fold_df.sensor_set==set_name)]
    row=dict(protocol=protocol,model=model_name,sensor_set=set_name,sensors=fs.sensors.iloc[0],
             n_features=int(fs.n_features.iloc[0]),n_evaluated=len(p),
             n_train_min=int(fs.n_train.min()),n_train_max=int(fs.n_train.max()),
             fold_f1_mean=float(fs.macro_f1.mean()),
             fold_f1_sd=float(fs.macro_f1.std(ddof=1)) if len(fs)>1 else np.nan,
             fit_seconds_median=float(fs.fit_seconds.median()),
             predict_us_per_cycle_median=float(fs.predict_us_per_cycle.median()))
    row.update(metric_dict(p.y_true,p.y_pred))
    majority=int(p.y_true.mode().iloc[0])
    row['constant_majority_macro_f1']=float(f1_score(p.y_true,np.full(len(p),majority),labels=[0,1],average='macro',zero_division=0))
    summary.append(row)
results=pd.DataFrame(summary)
results.to_csv(ROOT/'Results.csv',index=False,float_format='%.17g')
print(results[['protocol','model','sensor_set','macro_f1','recall_fault','tn','fp','fn','tp']].to_string(index=False))
versions={'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,
          'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__}
cpu_info='unknown'
if Path('/proc/cpuinfo').exists():
    cpu_info=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),cpu_info)
environment={'versions':versions,'platform':platform.platform(),'machine':platform.machine(),
             'cpu_model':cpu_info,'logical_cpus_visible':os.cpu_count(),
             'threadpools':threadpool_info(),'measured_threads':1,
             'execution_finished_utc':datetime.now(timezone.utc).isoformat()}
(OUT/'Environment.json').write_text(json.dumps(environment,indent=2),encoding='utf-8')
print(versions)

# %% [markdown]
# ## Графики
# Линии соединяют только три конкретных вложенных множества каналов. Это не
# зависимость от произвольного числа датчиков. Неопределённость генеральной
# совокупности не оценивается; доверительные полосы не рисуются.

# %%
plt.rcParams.update({'font.size':10,'figure.dpi':130,'savefig.dpi':220})
fig,axes=plt.subplots(1,2,figsize=(7.4,3.0),sharey=True,layout='constrained')
for ax,protocol,title in zip(axes,['group_cv','ordered_holdout'],['Групповая проверка','Конец последовательности']):
    for model_name,label,marker,color in [('LogisticRegression','Логистическая регрессия','o','#174a79'),('RandomForest','Random Forest','s','#9a421c')]:
        part=results[(results.protocol==protocol)&(results.model==model_name)].set_index('sensor_set').loc[['S1','S2','S3']]
        ax.plot([1,2,3],part.macro_f1,marker=marker,color=color,label=label,linewidth=1.5)
    ax.set_title(title,fontsize=10)
    ax.set_xticks([1,2,3],['S1','S2','S3']);ax.set_xlim(.7,3.3);ax.set_ylim(0,1.055)
    ax.grid(axis='y',alpha=.25);ax.set_xlabel('Заданный набор каналов')
axes[0].set_ylabel('macro-F1')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside upper center',ncols=2,frameon=False,fontsize=9)
fig.savefig(OUT/'Channel_Comparison.png',bbox_inches='tight')
plt.show()

fig,axes=plt.subplots(2,3,figsize=(8,4.5),layout='constrained')
for ax,(model_name,set_name) in zip(axes.flat,[(m,s) for m in ['LogisticRegression','RandomForest'] for s in ['S1','S2','S3']]):
    row=results[(results.protocol=='group_cv')&(results.model==model_name)&(results.sensor_set==set_name)].iloc[0]
    cm=np.array([[row.tn,row.fp],[row.fn,row.tp]],dtype=int)
    ax.imshow(cm,cmap='Blues')
    for i in range(2):
        for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    ax.set_xticks([0,1]);ax.set_yticks([0,1]);ax.set_xlabel('Прогноз');ax.set_ylabel('Факт')
    ax.set_title(('LR' if model_name=='LogisticRegression' else 'RF')+' / '+set_name)
fig.savefig(OUT/'Confusion_Matrices.png',bbox_inches='tight')
plt.show()

# %% [markdown]
# ## Автоматическая проверка результатов
# Пересчёт всех метрик из сохранённых предсказаний и проверка отсутствия
# пересечения серий/циклов. Точность и время из чужих публикаций не смешиваются
# с собственными результатами. Время зависит от компьютера и фоновой нагрузки.

# %%
loaded=pd.read_csv(ROOT/'Results.csv')
saved_predictions=pd.read_csv(OUT/'Predictions.csv')
for _,row in loaded.iterrows():
    p=saved_predictions[(saved_predictions.protocol==row.protocol)&(saved_predictions.model==row.model)&(saved_predictions.sensor_set==row.sensor_set)]
    recomputed=metric_dict(p.y_true,p.y_pred)
    for key,value in recomputed.items():
        assert np.isclose(row[key],value,rtol=0,atol=1e-12),(key,row[key],value)
    assert row.tn+row.fp+row.fn+row.tp==row.n_evaluated
assert digest(OUT/'Split_Manifest.csv')==CONFIG['split_manifest_sha256']
verification={'metrics_recomputed_from_saved_predictions':True,'disjoint_cycles':True,
              'disjoint_condition_runs':True,'minimum_gap_gt_5_cycles':True,
              'all_36_fits_completed':len(fold_df)==36,'no_convergence_warnings':not any(w['category']=='ConvergenceWarning' for w in warning_rows)}
(OUT/'Verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
print(verification)
