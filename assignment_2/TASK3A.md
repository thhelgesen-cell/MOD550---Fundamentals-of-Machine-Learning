# Task 3a: posterior calculation using f1 and cat

Reference observation: zero-based row 1143 of `data/motor_data.csv`.
Reference split: stratified 80/20, seed 12. Smoothing: alpha = 1.

Course references below use PDF page numbers:

- **G**: `04 Gaussian Naive Bayes.pdf`.
- **N**: `03 Naïve Bayesian Classifier.pdf`.

## 1. Inputs and training statistics

$$
x=57.06815396683624,\qquad cat=B.
$$

| Quantity | y = 0 | y = 1 |
|---|---:|---:|
| Training count n_c | 720 | 240 |
| Category B count | 211 | 30 |
| Mean of f1 | 50.202277833635826 | 56.79869935301428 |
| Sum of squared deviations | 27034.86299257502 | 9174.609162258666 |

## 2. Mean and sample variance

**G, PDF page 7**; class examples on pages 8 and 10.

$$
\hat\mu_c=\frac{1}{n_c}\sum_{i\in C_c}x_i,
\qquad
s_c^2=\frac{\sum_{i\in C_c}(x_i-\hat\mu_c)^2}{n_c-1}.
$$

$$
s_0^2=\frac{27034.86299257502}{719}=37.60064393960364,
\qquad s_0=6.131936393962648.
$$

$$
s_1^2=\frac{9174.609162258666}{239}=38.38748603455509,
\qquad s_1=6.195763555410672.
$$

## 3. Class priors

**G, PDF page 14**.

$$
P(y=0)=\frac{720}{960}=0.75,
\qquad P(y=1)=\frac{240}{960}=0.25.
$$

## 4. Category likelihoods

**N, PDF page 11**: add-one smoothing, adapted from three to four category levels.

$$
P(cat=B\mid y=c)=\frac{n_{B,c}+1}{n_c+4}.
$$

$$
P(B\mid y=0)=\frac{211+1}{720+4}=\frac{212}{724}=0.292817679558011.
$$

$$
P(B\mid y=1)=\frac{30+1}{240+4}=\frac{31}{244}=0.12704918032786885.
$$

## 5. Gaussian likelihood for class 0

**G, PDF page 7**; numerical density examples on pages 9 and 13.

$$
p(x\mid y=c)=\frac{1}{\sqrt{2\pi s_c^2}}
\exp\left(-\frac{(x-\hat\mu_c)^2}{2s_c^2}\right).
$$

$$
x-\hat\mu_0=57.06815396683624-50.202277833635826
=6.865876133200416.
$$

$$
(x-\hat\mu_0)^2=47.1402550764511.
$$

$$
\frac{1}{\sqrt{2\pi s_0^2}}=0.06505975515242156,
\qquad
-\frac{47.1402550764511}{2(37.60064393960364)}=-0.6268543585605946.
$$

$$
p(x\mid y=0)=0.06505975515242156\times e^{-0.6268543585605946}
$$

$$
=0.06505975515242156\times0.5342697816254732
=\boxed{0.03475946117789102}.
$$

## 6. Gaussian likelihood for class 1

**G, PDF pages 7 and 13**.

$$
x-\hat\mu_1=57.06815396683624-56.79869935301428
=0.26945461382196356.
$$

$$
(x-\hat\mu_1)^2=0.07260578890994351.
$$

$$
\frac{1}{\sqrt{2\pi s_1^2}}=0.06438952630028015,
\qquad
-\frac{0.07260578890994351}{2(38.38748603455509)}=-0.0009456960641364518.
$$

$$
p(x\mid y=1)=0.06438952630028015\times e^{-0.0009456960641364518}
$$

$$
=0.06438952630028015\times0.9990547509654573
=\boxed{0.06432866216271015}.
$$

## 7. Unnormalised scores

**G, PDF pages 18-21**: multiply the prior and both likelihoods.
**N, PDF page 13**: combine Gaussian and categorical feature models.

$$
w_c=P(y=c)\,p(f1=x\mid y=c)\,P(cat=B\mid y=c).
$$

$$
w_0=0.75\times0.03475946117789102\times0.292817679558011
=\boxed{0.007633638573597612}.
$$

$$
w_1=0.25\times0.06432866216271015\times0.12704918032786885
=\boxed{0.002043225949840179}.
$$

## 8. Normalisation and posterior

**G, PDF page 22**; complete two-feature formula on **N, PDF page 26**.

$$
Z=w_0+w_1=0.00967686452343779.
$$

$$
P(y=1\mid f1=x,cat=B)=\frac{w_1}{w_0+w_1}
=\frac{0.002043225949840179}{0.00967686452343779}
$$

$$
\boxed{P(y=1\mid f1=x,cat=B)=0.21114545366336337\approx21.11\%.}
$$

$$
P(y=0\mid f1=x,cat=B)=0.7888545463366368\approx78.89\%.
$$

## 9. Function comparison

The function call uses the same fitted two-feature model and the same test row:

```python
train, test = train_test_split(data.index, test_size=0.2,
                              random_state=12, stratify=data.y)
model = NaiveBayes(features=('f1', 'cat'), alpha=1)
model.fit(data.loc[train], data.loc[train, 'y'])
model.predict_proba(data.loc[[1143]])[0, 1]
```

| Method | P(y=1 given f1 and cat) |
|---|---:|
| Direct multiplication and normalisation | 0.21114545366336337 |
| NaiveBayes function | 0.2111454536633634 |
| Predicted class (threshold 0.5) | 0 |

Reference parameters and function output: [task3a_software_reference.json](results/task3a_software_reference.json).
