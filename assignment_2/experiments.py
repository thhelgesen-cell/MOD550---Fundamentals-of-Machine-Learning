"""Reproduce all AI-permitted experiments; no student interpretations generated."""
from pathlib import Path
import json
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import confusion_matrix, f1_score
from generate_data import main as generate_main
from beta_binomial import posterior, summary, density
from naive_bayes import NaiveBayes, FEATURES, LEVELS

BASE = Path(__file__).resolve().parent
OUT = BASE/'results'
FIG = BASE/'figures'
SEEDS = [12, 23, 34, 45, 56]
SUBSETS = [('f1',), ('f2',), ('cat',), ('f3','f4'), ('f1','cat'),
           ('f1','f2'), ('f1','f2','cat'), FEATURES]


def tree(seed, features=FEATURES):
    """Fit preprocessing on training rows only; fixed tree hyperparameters."""
    numeric = [f for f in features if f != 'cat']
    transforms = [('numeric', 'passthrough', numeric)] if numeric else []
    if 'cat' in features:
        transforms.append(('cat', OneHotEncoder(categories=[list(LEVELS)],
                                               handle_unknown='ignore'), ['cat']))
    return make_pipeline(ColumnTransformer(transforms), DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=5, random_state=seed))


def beta_experiments():
    """NIST example and explicitly hypothetical small pilot, with assumed priors."""
    cases = [('prior_dominant', 20, 180, 1, 5),
             ('likelihood_dominant', 1, 1, 26, 200)]
    rows = []
    x = np.linspace(0.00001, .99999, 10000)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (name, a, b, k, n) in zip(axs, cases):
        ap, bp = posterior(a, b, k, n)
        for label, aa, bb in [('prior', a, b), ('posterior', ap, bp)]:
            rows.append(dict(case=name, distribution=label, k=k, n=n, **summary(aa, bb)))
            ax.plot(x, density(x, aa, bb), label=label)
        # Integral-normalized binomial likelihood; binomial coefficient cancels.
        ax.plot(x, density(x, k+1, n-k+1), '--', label='likelihood (unit area)')
        ax.set(xlim=(0, .5), xlabel='Defect probability p', ylabel='Density', title=name)
        ax.legend()
    fig.tight_layout(); fig.savefig(FIG/'beta_cases.png', dpi=160); plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'beta_summary.csv', index=False)


def evaluate(data, train, test, split, seed):
    rows = []
    for name, model in [('Naive Bayes', NaiveBayes()), ('Decision tree', tree(seed))]:
        row = dict(split=split, seed=seed, model=name, n_train=len(train),
                   positive_train=int(data.loc[train,'y'].sum()),
                   pct_positive_train=100*data.loc[train,'y'].mean(), n_test=len(test),
                   positive_test=int(data.loc[test,'y'].sum()),
                   pct_positive_test=100*data.loc[test,'y'].mean(),
                   error=np.nan, sensitivity=np.nan, specificity=np.nan,
                   f1=np.nan, balanced_accuracy=np.nan, status='ok', warnings='')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                model.fit(data.loc[train], data.loc[train,'y'])
                pred = model.predict(data.loc[test])
                tn, fp, fn, tp = confusion_matrix(data.loc[test,'y'], pred, labels=[0,1]).ravel()
                sensitivity = tp/(tp+fn) if tp+fn else np.nan
                specificity = tn/(tn+fp) if tn+fp else np.nan
                row.update(error=float(np.mean(pred != data.loc[test,'y'])),
                           sensitivity=sensitivity, specificity=specificity,
                           f1=f1_score(data.loc[test,'y'], pred, zero_division=0),
                           balanced_accuracy=(sensitivity+specificity)/2,
                           tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
                if not tp+fn:
                    row['status'] = 'Sensitivity undefined: no positives in test'
            except ValueError as exc:
                row['status'] = f'{type(exc).__name__}: {exc}'
            row['warnings'] = ' | '.join(str(w.message) for w in caught)
        rows.append(row)
    return rows


def classification(data):
    rows = evaluate(data, data.index[data.y == 1], data.index[data.y == 0], 'A', 12)
    for split in ('B', 'C'):
        for seed in SEEDS:
            train, test = train_test_split(data.index, test_size=.2, random_state=seed,
                                           stratify=data.y if split == 'C' else None)
            rows.extend(evaluate(data, train, test, split, seed))
    result = pd.DataFrame(rows)
    result.to_csv(OUT/'split_metrics.csv', index=False)
    result.groupby(['split','model'])[['error','sensitivity','specificity','f1','balanced_accuracy']].agg(
        ['mean','std','min','max']).to_csv(OUT/'split_summary.csv')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for offset, name in [(-.18,'Naive Bayes'), (.18,'Decision tree')]:
        for i, split in enumerate(('A','B','C')):
            vals = result.loc[(result.split == split)&(result.model == name),'sensitivity'].dropna()
            if len(vals):
                mean = vals.mean()
                ax.bar(i+offset, mean, width=.34,
                       yerr=np.array([[mean-vals.min()], [vals.max()-mean]]),
                       capsize=4, color='C0' if offset < 0 else 'C1',
                       label=name if split == 'B' else None)
                ax.scatter(np.full(len(vals), i+offset), vals, color='black', s=15, zorder=3)
            else:
                ax.text(i+offset, .06, 'N/A', ha='center', rotation=90)
    ax.set(xticks=[0,1,2], xticklabels=['A','B','C'], ylim=(0,1.08),
           ylabel='Sensitivity', title='Sensitivity: mean and min-max over seeds; dots = runs')
    ax.legend(); fig.tight_layout(); fig.savefig(FIG/'sensitivity.png', dpi=160); plt.close(fig)


def special_experiments(data):
    train, test = train_test_split(data.index, test_size=.2, random_state=12, stratify=data.y)
    pd.DataFrame({'row_id':train}).to_csv(OUT/'reference_train_ids.csv', index=False)
    pd.DataFrame({'row_id':test}).to_csv(OUT/'reference_test_ids.csv', index=False)
    # Task 3a: export only fitted parameters, selected input, and software output.
    # The student must independently do the factor arithmetic on paper.
    point = data.loc[[test[0]]]
    model = NaiveBayes(features=('f1','cat')).fit(data.loc[train], data.loc[train,'y'])
    reference = dict(row_id=int(test[0]), input=point.iloc[0].to_dict(),
                     means=model.means[:,0].tolist(), variances=model.variances[:,0].tolist(),
                     class_counts=data.loc[train,'y'].value_counts().sort_index().tolist(),
                     category_counts=pd.crosstab(data.loc[train,'cat'],data.loc[train,'y']).to_dict(),
                     alpha=1, levels=list(LEVELS), software_probability=float(model.predict_proba(point)[0,1]))
    (OUT/'task3a_software_reference.json').write_text(json.dumps(reference, indent=2)+'\n')
    removed = train[(data.loc[train,'y'].to_numpy() == 1)&(data.loc[train,'cat'].to_numpy() == 'A')]
    stress_train = train[~np.isin(train, removed)]
    rare_point = data.loc[[next(i for i in test if data.loc[i,'cat'] == 'A')]]
    rows=[]
    for alpha in (0,1):
        fitted=NaiveBayes(alpha=alpha).fit(data.loc[stress_train],data.loc[stress_train,'y'])
        rows.append(dict(alpha=alpha, removed_rows=len(removed),
                         removed_ids=','.join(map(str,removed)), test_row=int(rare_point.index[0]),
                         positive_probability=fitted.predict_proba(rare_point)[0,1]))
    pd.DataFrame(rows).to_csv(OUT/'smoothing.csv', index=False)
    # Manually specified candidates; identical training folds, no held-out test scoring.
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=12)
    cv_rows=[]
    training=data.loc[train].reset_index(drop=True)
    for features in SUBSETS:
        for fold,(fit,valid) in enumerate(cv.split(training,training.y),1):
            model=NaiveBayes(features=features).fit(training.iloc[fit],training.iloc[fit].y)
            score=f1_score(training.iloc[valid].y,model.predict(training.iloc[valid]),zero_division=0)
            cv_rows.append(dict(features='+'.join(features),fold=fold,f1=score))
    scores=pd.DataFrame(cv_rows); scores.to_csv(OUT/'feature_cv_folds.csv',index=False)
    scores.groupby('features').f1.agg(['mean','std','min','max']).sort_values(
        'mean',ascending=False).to_csv(OUT/'feature_cv_summary.csv')
    # Predeclared numeric ablation on the same folds, for model/feature comparison.
    ablation=[]
    for features in [('f1','cat'), ('f1','f2','cat'), FEATURES]:
        for name in ('Naive Bayes','Decision tree'):
            for fold,(fit,valid) in enumerate(cv.split(training,training.y),1):
                model=NaiveBayes(features=features) if name == 'Naive Bayes' else tree(12,features)
                model.fit(training.iloc[fit],training.iloc[fit].y)
                ablation.append(dict(features='+'.join(features),model=name,fold=fold,
                    f1=f1_score(training.iloc[valid].y,model.predict(training.iloc[valid]),zero_division=0)))
    pd.DataFrame(ablation).to_csv(OUT/'ablation_cv.csv',index=False)


def make_results():
    """Render factual tables only; student prose remains empty."""
    names=['beta_summary','smoothing','feature_cv_summary','split_metrics']
    text=['# Generated numerical results\n']
    for name in names:
        table=pd.read_csv(OUT/f'{name}.csv')
        text.extend([f'## {name}\n','\n'.join(['| '+' | '.join(map(str,table.columns))+' |', '| '+' | '.join(['---']*len(table.columns))+' |'] + ['| '+' | '.join('' if pd.isna(v) else str(v) for v in row)+' |' for row in table.itertuples(index=False,name=None)]),''])
    (BASE/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    generate_main()
    data=pd.read_csv(BASE/'data/motor_data.csv')
    beta_experiments(); classification(data); special_experiments(data); make_results()
    print('All experiment outputs saved.')


if __name__ == '__main__':
    main()
