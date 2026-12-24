"""Эксперимент U2: покрытие новых товаров, интерес и совместные покупки.

При наличии подготовленных parquet используются train и test, иначе формируется
контрольный журнал с seed=42. Результаты записываются в reports/s4/u2.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.feature_store import FeatureStore

ROOT = Path(__file__).resolve().parents[1]
PALETTE = ['#52525B', '#2B4C7E', '#4A7C59', '#B85D43']


def load_data():
    data = ROOT / 'data' / 'processed'
    required = [data / name for name in ('events_sessionized.parquet', 'sessions_meta.parquet', 'session_targets.parquet', 'sku_catalog_clean.parquet')]
    if all(p.exists() for p in required):
        events, sessions, targets, catalog = (pd.read_parquet(p) for p in required)
        sessions = sessions.sort_values('session_start_ts')
        train_sessions = sessions.loc[sessions['split'].eq('train'), ['session_id', 'user_client_id']]
        eval_sessions = sessions.loc[sessions['split'].eq('test')].head(100)
        train = events.merge(train_sessions, on=['session_id', 'user_client_id'], how='inner')
        targets = targets.merge(eval_sessions[['session_id', 'user_client_id']], on=['session_id', 'user_client_id'], how='inner')
        users = eval_sessions['user_client_id'].unique()
        history = events.loc[events['user_client_id'].isin(users)].copy()
        return train, history, eval_sessions, targets, catalog, 'реальные данные, train/test, не более 100 тестовых сессий'
    rng = np.random.default_rng(42)
    catalog = pd.DataFrame({'sku': np.arange(1001, 1081, dtype='int64'), 'sku_name': [f'Товар {i}' for i in range(80)], 'category': [f'Категория {i//20}' for i in range(80)]})
    rows, sessions, targets = [], [], []
    base = pd.Timestamp('2026-01-01', tz='UTC')
    for user in range(40):
        habits = rng.choice(catalog['sku'].to_numpy(), size=8, replace=False)
        new_item = int(rng.choice(catalog.loc[~catalog['sku'].isin(habits),'sku']))
        for visit in range(4):
            sid = f'{user}-{visit}'
            ts = base + pd.Timedelta(days=visit * 7)
            if visit < 3:
                for sku in rng.choice(habits, size=3, replace=False):
                    rows.append((user,sid,ts,int(sku),'to_cart','',1))
                interest = int(rng.choice(catalog['sku'].to_numpy()))
                rows.append((user,sid,ts + pd.Timedelta(hours=1),interest,'view','',0))
                # Четыре группы глубины интереса: нет, 1, 3, 3 + поиск.
                if user % 4 and (visit == 0 or user % 4 in (2, 3)):
                    rows.append((user,sid,ts + pd.Timedelta(hours=2),new_item,'view','',0))
                if user % 4 == 3 and visit == 1:
                    rows.append((user,sid,ts + pd.Timedelta(hours=3),new_item,'search',f'товар {new_item-1001}',0))
            else:
                sessions.append((sid,user,ts,'test'))
                for sku in [int(habits[0]),new_item]: targets.append((sid,user,sku,1))
    events = pd.DataFrame(rows,columns=['user_client_id','session_id','timestamp','sku','action_type','search_query','is_cart_add'])
    events['action_family'] = events['action_type']
    return events, events, pd.DataFrame(sessions,columns=['session_id','user_client_id','session_start_ts','split']), pd.DataFrame(targets,columns=['session_id','user_client_id','sku','target']), catalog, 'синтетический контрольный журнал, seed=42'


def run():
    train, history, sessions, targets, catalog, data_source = load_data()
    fs = FeatureStore().fit(train, catalog)
    features = fs.build_offline_dataset(sessions, history, catalog, targets, top_k=min(150, len(catalog)))
    if features.empty or targets.empty:
        raise ValueError('Недостаточно данных для оценки')
    # Знаменатель содержит все новые целевые товары, включая отсутствующие в кандидатах.
    adds = history.loc[history['is_cart_add'].eq(1) & history['sku'].notna(), ['user_client_id','sku','timestamp']].copy()
    adds['timestamp'] = pd.to_datetime(adds['timestamp'], utc=True, format='mixed')
    actual = targets.loc[targets['target'].eq(1), ['session_id','user_client_id','sku']].drop_duplicates().merge(sessions[['session_id','user_client_id','session_start_ts']], on=['session_id','user_client_id'])
    prior = actual.merge(adds,on=['user_client_id','sku'],how='left')
    seen = prior.loc[prior['timestamp'].lt(pd.to_datetime(prior['session_start_ts'],utc=True,format='mixed')), ['session_id','user_client_id','sku']].drop_duplicates().assign(seen=1)
    actual = actual.merge(seen,on=['session_id','user_client_id','sku'],how='left')
    actual = actual.loc[actual['seen'].isna(), ['session_id','user_client_id','sku']]
    total = max(len(actual),1)
    ks = [10,30,50,80]
    configs = {'Только популярные':['source_cold'], '+ просмотры и поиск':['source_cold','source_search'], '+ совместные покупки':['source_cold','source_search','source_collab']}
    curves = {}
    for label, flags in configs.items():
        selected = features.loc[features[flags].eq(1).any(axis=1)].sort_values(['session_id','user_client_id','candidate_raw_score','sku'],ascending=[True,True,False,True]).copy()
        selected['position'] = selected.groupby(['session_id','user_client_id']).cumcount()+1
        curves[label] = []
        for k in ks:
            hits = actual.merge(selected.loc[selected['position'].le(k), ['session_id','user_client_id','sku']].drop_duplicates(),on=['session_id','user_client_id','sku'],how='inner')
            curves[label].append(len(hits)/total)
    all_targets = targets.loc[targets['target'].eq(1), ['session_id','user_client_id','sku']].drop_duplicates()
    matching = features.merge(all_targets,on=['session_id','user_client_id','sku'],how='inner')
    sources = ['source_habit','source_search','source_collab','source_cold']
    contributions = [float(matching[col].sum()/max(len(all_targets),1)) for col in sources]
    new = features.loc[features['is_new_item'].eq(1)].copy()
    views, searches = new['feat_u2s_view_count'], new['feat_u2s_search_hits']
    groups = [views.eq(0)&searches.eq(0), views.between(1,2)&searches.eq(0), views.ge(3)&searches.eq(0), views.gt(0)&searches.gt(0)]
    conversion = [float(new.loc[mask,'target'].mean()) if mask.any() else 0.0 for mask in groups]
    cooc = features['feat_u2s_category_cooccurrence'].dropna()
    metrics = {f'recall_{name}_{k}': round(values[i],6) for name,values in zip(['cold','interest','collab'],curves.values()) for i,k in enumerate(ks)}
    metrics.update({f'source_{name}':round(value,6) for name,value in zip(['habit','search','collab','cold'],contributions)})
    metrics.update({f'conversion_{i}':round(value,6) for i,value in enumerate(conversion)})
    metrics.update({'new_targets':len(actual),'cooc_low_share':round(float(cooc.lt(.15).mean()),6),'cooc_high_share':round(float(cooc.ge(.15).mean()),6)})
    out = ROOT / 'reports' / 's4' / 'u2'
    out.mkdir(parents=True,exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes=plt.subplots(1,2,figsize=(14.5,5.4),facecolor='white')
    fig.subplots_adjust(wspace=.28)
    for (name,values),color in zip(curves.items(),PALETTE): axes[0].plot(ks,np.array(values)*100,marker='o',label=name,color=color)
    axes[0].set(title='Покрытие новых покупок',xlabel='Число кандидатов M',ylabel='Exploration Recall @ M, %')
    axes[0].legend(fontsize=9)
    axes[1].bar(['Привычки','Поиск','Совместные','Популярные'],np.array(contributions)*100,color=PALETTE)
    axes[1].set(title='Вклад источников в покупки',ylabel='Доля всех целевых покупок, %')
    for ax in axes: ax.grid(axis='y',color='#E5E7EB',alpha=.8); ax.set_axisbelow(True)
    fig.savefig(out/'plot_1.png',dpi=200,bbox_inches='tight'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14.5,5.4),facecolor='white'); fig.subplots_adjust(wspace=.28)
    axes[0].bar(['Нет','1–2','3+','Поиск и\nпросмотр'],np.array(conversion)*100,color=PALETTE)
    axes[0].set(title='Первая покупка и интерес',xlabel='Просмотры',ylabel='Доля покупок, %')
    axes[1].hist(cooc,bins=np.linspace(0,1,11),color=PALETTE[1],edgecolor='white')
    axes[1].axvline(.15,color=PALETTE[3],label='Порог 0,15'); axes[1].legend()
    axes[1].set(title='Совместные покупки в категории',xlabel='Доля совместных корзин',ylabel='Число кандидатов')
    for ax in axes: ax.grid(axis='y',color='#E5E7EB',alpha=.8); ax.set_axisbelow(True)
    fig.savefig(out/'plot_2.png',dpi=200,bbox_inches='tight'); plt.close(fig)
    lines=['# Итоги U2: формирование кандидатов','', '## 1. Задача и метод', f'Источник: {data_source}. Интервал = медиана(tᵢ − tᵢ₋₁) положительных промежутков между корзинами с товаром. Медиана устойчива к длинным паузам; при нехватке данных используем медиану товара, категории или 14 дней.', '', '## 2. Exploration Recall @ M', '', '| Источник | M=10 | M=30 | M=50 | M=80 |','|---|---:|---:|---:|---:|']
    for name,values in curves.items(): lines.append('| '+name+' | '+' | '.join(f'{v:.1%}' for v in values)+' |')
    lines += ['', '## 3. Основные результаты', f'- Новых целевых покупок: {len(actual)}.', f'- Покрытие при M=80 с совместными покупками: {curves["+ совместные покупки"][-1]:.1%}.', f'- Доля строк с совместными покупками в категории от 0,15: {metrics["cooc_high_share"]:.1%}.', '', '## 4. Ограничения', 'Контрольные данные не доказывают качество на реальных покупателях; источники могут пересекаться. Результат ограничен составом кандидатов и тестовой выборкой.']
    (out/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Источник: {data_source}; новых целевых покупок: {len(actual)}; отчёт: {out}')

if __name__ == '__main__': run()
