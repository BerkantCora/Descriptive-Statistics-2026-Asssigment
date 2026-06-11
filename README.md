# Sleep and the Allocation of Time
### A Professional Cross-Sectional Data Analysis Report

> **Data Source:** Biddle, J.E. & Hamermesh, D.S. (1990). "Sleep and the Allocation of Time." *Journal of Political Economy*, 98(5), 922-943.  
> **Dataset:** `sleep75` from Wooldridge, J.M. *Introductory Econometrics: A Modern Approach* (ISBN: 9781111531041)  
> **Response Variable:** `sleep` — minutes of nighttime sleep per week  
> **Author:** Berkant  
> **Date:** June 2026

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Data Description](#2-data-description)
3. [Data Wrangling](#3-data-wrangling)
4. [Exploratory Data Analysis](#4-exploratory-data-analysis)
5. [Cross-Sectional Graphics](#5-cross-sectional-graphics)
6. [Statistical Modeling](#6-statistical-modeling)
7. [Model Diagnostics](#7-model-diagnostics)
8. [Discussion & Econometric Issues](#8-discussion--econometric-issues)
9. [Conclusion](#9-conclusion)
10. [References](#10-references)
11. [Reproducibility](#11-reproducibility)

---

## 1. Introduction

Sleep is a fundamental human activity that occupies roughly one-third of our lives. In their seminal 1990 paper, **Biddle and Hamermesh** investigate how individuals allocate time between sleep, work, and leisure activities using cross-sectional data from the United States. Their central hypothesis is that sleep is not merely a biological necessity but also an economic choice — individuals trade off sleep against market work and leisure.

This report presents a comprehensive data analysis of the `sleep75` dataset, which contains 706 observations from a 1975 cross-sectional survey. The analysis includes:

- **Exploratory Data Analysis (EDA)** with descriptive statistics and distribution analysis
- **Cross-sectional graphics** visualizing relationships among key variables
- **Data wrangling** addressing missing values and econometric challenges
- **Statistical modeling** using OLS regression with `sleep` (nighttime sleep in minutes per week) as the response variable

A key econometric challenge in this dataset is that **hourly wage is missing for non-workers** (24.65% of observations), and even when observed, **wage may be endogenous** in the sleep equation.

---

## 2. Data Description

### 2.1 Dataset Overview

| Feature | Value |
|---------|-------|
| **Observations** | 706 |
| **Variables** | 34 |
| **Source** | 1975 CPS (Current Population Survey) |
| **Unit of Analysis** | Individual |
| **Response Variable** | `sleep` (minutes/week) |

### 2.2 Key Variables

| Variable | Description | Type |
|----------|-------------|------|
| `sleep` | Minutes of nighttime sleep per week | Continuous |
| `slpnaps` | Minutes of sleep including naps per week | Continuous |
| `totwrk` | Minutes worked per week | Continuous |
| `educ` | Years of schooling | Continuous |
| `age` | Age in years | Continuous |
| `agesq` | Age squared | Continuous |
| `hrwage` | Hourly wage (missing for non-workers) | Continuous |
| `lhrwage` | Log hourly wage | Continuous |
| `earns74` | Total earnings in 1974 | Continuous |
| `male` | =1 if male | Binary |
| `marr` | =1 if married | Binary |
| `gdhlth` | =1 if good/excellent health | Binary |
| `inlf` | =1 if in labor force | Binary |
| `yngkid` | =1 if children under 3 | Binary |
| `south` | =1 if lives in South | Binary |
| `smsa` | =1 if lives in SMSA | Binary |
| `union` | =1 if union member | Binary |
| `black` | =1 if Black | Binary |

### 2.3 Descriptive Statistics

| Statistic | sleep | totwrk | educ | age | hrwage* |
|-----------|-------|--------|------|-----|---------|
| **Mean** | 3,266.36 | 2,122.92 | 12.78 | 38.82 | 5.08 |
| **Std Dev** | 444.41 | 947.47 | 2.78 | 11.34 | 3.70 |
| **Min** | 755 | 0 | 1 | 23 | 0.35 |
| **Median** | 3,270.50 | 2,288 | 12 | 36 | 4.38 |
| **Max** | 4,695 | 6,415 | 17 | 65 | 35.51 |
| **N** | 706 | 706 | 706 | 706 | 532 |

*\*hrwage available only for workers (n=532)*

The average person in this sample sleeps approximately **3,266 minutes per week** (~46.7 hours, or ~6.67 hours per night) and works about **2,123 minutes per week** (~35.4 hours). The sample is 57% male and 82% married.

---

## 3. Data Wrangling

### 3.1 Missing Value Analysis

The dataset has a **targeted missing data pattern**: only `hrwage` and `lhrwage` have missing values (174 observations, 24.65%), corresponding exactly to individuals **not in the labor force** (`inlf = 0`).

| Variable | Missing | Percent |
|----------|---------|---------|
| `hrwage` | 174 | 24.65% |
| `lhrwage` | 174 | 24.65% |
| All others | 0 | 0.00% |

This is a **structural missing pattern** — wages are not randomly missing but systematically absent for non-workers. This creates two econometric challenges:

1. **Sample selection bias**: Any model including wages is estimated only on workers, potentially introducing selection bias (Heckman, 1979).
2. **Endogeneity**: Even among workers, wages may be endogenous — higher wages increase the opportunity cost of sleep (substitution effect), but higher income enables more leisure (income effect).

### 3.2 Data Preparation Steps

1. **Dataset acquisition**: Downloaded from Boston College Wooldridge archive (`sleep75.dta`)
2. **Format conversion**: Stata `.dta` converted to CSV for transparency
3. **Variable verification**: All 34 variables confirmed with no unexpected missing values
4. **Derived variables**: Education groups created for categorical analysis
5. **Subsetting**: Worker-only sample (n=532) created for wage-inclusive models

---

## 4. Exploratory Data Analysis

### 4.1 Distribution of Sleep (Response Variable)

![Sleep Distribution](figures/sleep_distribution.png)

**Key Findings:**
- The distribution of nighttime sleep is approximately **normal** with a slight negative skew (-0.473)
- Mean sleep (3,266 min/week) is very close to the median (3,271 min/week), confirming near-symmetry
- The kurtosis (5.33) is **leptokurtic** (heavier tails than normal), indicating some individuals sleep substantially more or less than average
- The minimum of 755 min/week (~1.5 hours/night) suggests potential data quality concerns at the extremes

### 4.2 Pairwise Relationships

![Pairplot](figures/pairplot.png)

The pairplot reveals:
- A clear **negative linear relationship** between `sleep` and `totwrk`
- `age` and `educ` show relatively weak direct relationships with sleep
- `totwrk` and `age` exhibit interesting patterns — younger and older individuals tend to work fewer minutes

### 4.3 Correlation Analysis

![Correlation Heatmap](figures/correlation_heatmap.png)

**Notable Correlations with `sleep`:**
- `totwrk` (r = -0.32): **Strongest predictor** — more work, less sleep
- `male` (r = -0.01): Negligible linear correlation, but significant in regression
- `age` (r = 0.08): Weak positive — older individuals sleep slightly more
- `hrwage` (r = 0.03): Near-zero correlation with sleep

---

## 5. Cross-Sectional Graphics

### 5.1 Sleep vs. Total Work

![Sleep vs Total Work](figures/sleep_vs_totwrk.png)

This is the **most important bivariate relationship** in the dataset. The scatter plot clearly shows:
- A **negative linear relationship** (r = -0.318): each additional minute of work reduces sleep by approximately 0.15 minutes
- **Non-workers** (totwrk = 0, n=124) tend to have higher sleep values
- The OLS fit line among workers has a slope of approximately -0.151
- Substantial individual variation around the trend, reflecting the influence of other factors

### 5.2 Sleep vs. Age

![Sleep vs Age](figures/sleep_vs_age.png)

- The relationship between age and sleep appears **quadratic** — sleep initially decreases with age, then increases for older individuals
- This U-shaped pattern is consistent with lifecycle labor supply theory: individuals in prime working years (30-50) sleep less

### 5.3 Sleep by Education Level

![Sleep by Education](figures/sleep_by_education.png)

- **Higher education is associated with slightly less sleep**, consistent with higher opportunity costs of time
- The most educated group (17+ years) shows the lowest median sleep
- High school graduates (9-12 years) show the greatest variance in sleep patterns

### 5.4 Sleep by Demographic Groups

![Sleep by Demographics](figures/sleep_by_demographics.png)

**Gender:** Males sleep slightly less than females on average  
**Marital Status:** Married individuals show similar sleep patterns to unmarried  
**Health:** Individuals in good/excellent health sleep slightly less than those in poor/fair health  
**Labor Force:** Those in the labor force sleep significantly less than non-participants

### 5.5 Wage Analysis

![Wage Analysis](figures/wage_analysis.png)

- The hourly wage distribution is **right-skewed** (mean $5.08 > median $4.38)
- There is essentially **no linear relationship** between hourly wage and sleep among workers
- This near-zero correlation is economically interesting: the substitution effect (higher wages -> less sleep) and income effect (higher income -> more sleep) may offset each other

### 5.6 Work Composition

![Work Composition](figures/work_composition.png)

- Workers with a **second job** sleep less than those with only a main job
- The total work distribution among workers centers around 2,300 minutes/week (~38 hours)

---

## 6. Statistical Modeling

### 6.1 Model Specification Strategy

I estimate four OLS regression models, progressively building complexity:

| Model | Specification | N | Purpose |
|-------|--------------|---|---------|
| **Model 1** | sleep ~ totwrk | 706 | Baseline bivariate |
| **Model 2** | sleep ~ totwrk + educ + age + agesq + male + marr + yngkid + gdhlth + south + smsa | 706 | Full sample, key controls |
| **Model 3** | Model 2 + union + black + selfe + prot | 706 | Extended controls |
| **Model 4** | sleep ~ totwrk + lhrwage + educ + age + agesq + male + marr + yngkid + gdhlth | 532 | Workers only, with wages |

### 6.2 Model 1: Simple Regression

```
sleep = 3586.38 - 0.1507 * totwrk
         (38.91)   (0.017)
         
R² = 0.103, Adj. R² = 0.102, F = 81.09, p < 0.001, n = 706
```

**Interpretation:**
- Each additional minute of work per week reduces nighttime sleep by **0.151 minutes** (highly significant, p < 0.001)
- Equivalently, **one additional hour of work reduces sleep by ~9 minutes**
- Work alone explains approximately **10.3%** of the variation in sleep

### 6.3 Model 2: Multiple Regression

```
                     Coef.    Std. Err.     t      P>|t|
const             3638.25     240.04     15.16    0.000 ***
totwrk              -0.17       0.02     -9.18    0.000 ***
educ                -8.28       5.87     -1.41    0.159
age                 -4.25      11.42     -0.37    0.710
agesq                0.07       0.14      0.53    0.599
male                84.34      34.77      2.43    0.016 *
marr                44.76      41.98      1.07    0.287
yngkid             -20.37      50.05     -0.41    0.684
gdhlth             -72.24      52.67     -1.37    0.171
south               97.25      42.16      2.31    0.021 *
smsa               -43.64      34.06     -1.28    0.201

Adj. R² = 0.125, F = 11.11, p < 0.001
```

**Key Findings:**
- **totwrk** remains highly significant (p < 0.001): each minute of work reduces sleep by 0.17 minutes
- **male** is significant (p = 0.016): males sleep approximately **84 minutes more per week** than females, holding other factors constant
- **south** is significant (p = 0.021): southerners sleep approximately **97 minutes more per week**
- Education, age, marital status, and health are **not statistically significant** at the 5% level

### 6.4 Model 3: Extended Model (Preferred)

```
                     Coef.    Std. Err.     t      P>|t|
const             3758.10     240.82     15.61    0.000 ***
totwrk              -0.17       0.02     -9.05    0.000 ***
educ                -7.48       6.14     -1.22    0.223
age                 -5.66      11.48     -0.49    0.622
agesq                0.09       0.14      0.66    0.512
male                87.44      35.34      2.47    0.014 *
marr                37.91      42.69      0.89    0.375
yngkid             -14.82      50.93     -0.29    0.771
gdhlth             -75.65      53.16     -1.42    0.155
south              101.42      42.37      2.39    0.017 *
smsa               -38.73      34.39     -1.13    0.261
union                9.62      38.90      0.25    0.805
black              -68.66      72.80     -0.94    0.346
selfe               27.60      47.31      0.58    0.560
prot                19.80      34.89      0.57    0.571

Adj. R² = 0.122, F = 8.02, p < 0.001
```

**The extended model confirms the robustness of key findings:**
- The effect of **totwrk** is stable across all specifications (-0.17)
- **male** and **south** remain the only significant demographic variables
- Adding union, race, self-employment, and religion variables does not meaningfully improve the model

### 6.5 Model 4: Wage Model (Workers Only)

```
                     Coef.    Std. Err.     t      P>|t|
const             3778.48     272.00     13.89    0.000 ***
totwrk              -0.15       0.02     -7.31    0.000 ***
lhrwage              7.96      33.58      0.24    0.813
educ                -8.45       7.38     -1.15    0.253
age                 -6.66      12.86     -0.52    0.605
agesq                0.10       0.15      0.65    0.518
male                31.03      43.41      0.71    0.475
marr                58.38      47.26      1.24    0.217
yngkid              55.69      54.89      1.01    0.311
gdhlth             -74.81      57.92     -1.29    0.197

Adj. R² = 0.106, F = 8.01, p < 0.001
```

**Critical Finding:** The log hourly wage coefficient is **not statistically significant** (p = 0.813). This means that among workers, the wage rate has no detectable effect on sleep. As Biddle and Hamermesh discuss, this could result from:
1. Offsetting income and substitution effects
2. Endogeneity bias (wage is not truly exogenous)
3. The relevant margin being work hours, not the wage rate

### 6.6 Model Comparison

![Model Comparison](figures/model_comparison.png)

| Model | Adj. R² | AIC | BIC | F-stat | N |
|-------|---------|-----|-----|--------|---|
| Model 1 | 0.1020 | 10,538 | 10,547 | 81.09 | 706 |
| Model 2 | 0.1254 | 10,529 | 10,579 | 11.11 | 706 |
| Model 3 | 0.1223 | 10,535 | 10,603 | 8.02 | 706 |
| Model 4 | 0.1062 | 7,914 | 7,957 | 8.01 | 532 |

- **Model 2** has the best Adj. R² (0.125) and lowest AIC among full-sample models
- Adding the extra variables in Model 3 actually **decreases** Adj. R² slightly, suggesting overfitting
- Model 4 (workers only) has lower Adj. R² due to sample restriction and the non-significant wage variable

### 6.7 Coefficient Visualization

![Coefficient Plots](figures/coefficient_plots.png)

---

## 7. Model Diagnostics

### 7.1 Diagnostic Plots

![Model Diagnostics](figures/model_diagnostics.png)

**Residuals vs. Fitted:** The LOWESS curve is approximately flat around zero, indicating no severe nonlinearity. The spread appears roughly constant.

**Q-Q Plot:** The residuals deviate from normality in the tails, particularly the left tail. This is consistent with the leptokurtic distribution noted earlier.

**Residual Distribution:** The KDE roughly follows the normal distribution but with heavier tails.

**Scale-Location Plot:** The LOWESS curve is relatively flat, suggesting approximate homoscedasticity.

### 7.2 Formal Diagnostic Tests

| Test | Statistic | p-value | Conclusion |
|------|-----------|---------|------------|
| **Breusch-Pagan** (Heteroscedasticity) | 17.03 | 0.255 | No evidence of heteroscedasticity |
| **Anderson-Darling** (Normality) | 2.12 | 0.000 | Residuals not normally distributed |
| **Jarque-Bera** (Normality) | 186.37 | 0.000 | Non-normal (excess kurtosis = 5.33) |
| **Durbin-Watson** (Autocorrelation) | 1.94 | — | No autocorrelation (close to 2) |

### 7.3 Multicollinearity (VIF Analysis)

| Variable | VIF |
|----------|-----|
| male | 1.23 |
| age | 1.21 |
| totwrk | 1.20 |
| educ | 1.17 |
| yngkid | 1.16 |
| smsa | 1.10 |
| gdhlth | 1.09 |
| marr | 1.08 |
| south | 1.07 |

**All VIF values are well below 5**, indicating **no multicollinearity problems**. The model's predictor variables are largely independent of each other.

---

## 8. Discussion & Econometric Issues

### 8.1 The Missing Wage Problem

The most significant econometric issue in this dataset is that **hourly wages are observed only for workers** (532 out of 706 individuals). This creates a sample selection problem:

- If we include wages in the sleep equation, we restrict our sample to workers only
- Workers are not a random sample of the population — they self-select into the labor force based on unobserved characteristics (e.g., motivation, health) that may also affect sleep
- **Heckman's (1979) two-step procedure** could be applied to correct for this selection bias

### 8.2 Potential Endogeneity of Wages

Even if wages were observed for everyone, there are theoretical reasons to believe wages are **endogenous** in the sleep equation:

1. **Reverse causality:** Poor sleep could reduce productivity and thus wages
2. **Omitted variables:** Unobserved ability or health conditions affect both wages and sleep
3. **Simultaneity:** Sleep, work, and wages are jointly determined in a time allocation model

**Instrumental variables (IV)** estimation would be needed to address this endogeneity. Potential instruments for wages might include parental education or local labor market conditions.

### 8.3 Why the Low R²?

The adjusted R² values (0.10–0.13) may seem low, but this is **typical for cross-sectional data** on individual behavior:

- Sleep is influenced by many unobservable factors (stress, sleep disorders, lifestyle choices, genetics)
- The model captures the systematic, economic determinants of sleep
- The F-statistics are highly significant (p < 0.001), confirming that the models collectively explain meaningful variation

### 8.4 Model Selection Rationale

I recommend **Model 2** as the preferred specification because:
1. It has the highest Adjusted R² (0.125) among full-sample models
2. It includes theoretically motivated controls without overfitting
3. It avoids the sample selection problem by not including wages
4. Key findings (totwrk, male, south effects) are robust across all specifications

---

## 9. Conclusion

### Key Findings

1. **Work is the primary determinant of sleep:** Each additional hour of work per week reduces nighttime sleep by approximately **9 minutes** (p < 0.001). This is the most robust finding across all model specifications.

2. **Gender matters:** Males sleep approximately **87 minutes more per week** (~12.4 min/night) than females, controlling for work and demographics.

3. **Regional differences:** Southern residents sleep approximately **101 minutes more per week** (~14.4 min/night) compared to non-Southerners.

4. **Wages don't predict sleep:** The hourly wage rate has no statistically significant effect on sleep, suggesting that income and substitution effects may cancel out, or that the wage variable is endogenous.

5. **Education, age, and marital status** are not significant predictors of sleep after controlling for work hours.

6. **Diagnostic validity:** The model shows no heteroscedasticity, no autocorrelation, and no multicollinearity. Non-normality in the residuals is driven by excess kurtosis but does not invalidate OLS inference given the large sample size (CLT).

### Limitations

- Cross-sectional data cannot establish **causal** relationships
- The 1975 data may not reflect modern sleep patterns
- Self-reported sleep data may contain **measurement error**
- The wage endogeneity issue remains unresolved without IV estimation

---

## 10. References

1. Biddle, J.E. & Hamermesh, D.S. (1990). "Sleep and the Allocation of Time." *Journal of Political Economy*, 98(5), 922-943.
2. Wooldridge, J.M. (2013). *Introductory Econometrics: A Modern Approach*, 5th Edition. Cengage Learning.
3. Heckman, J.J. (1979). "Sample Selection Bias as a Specification Error." *Econometrica*, 47(1), 153-161.

---

## 11. Reproducibility

### Project Structure

```
Extra Project/
├── README.md              # This report
├── analysis.py            # Main analysis script
├── download_data.py       # Data acquisition script
├── requirements.txt       # Python dependencies
├── data/
│   ├── sleep75.csv        # Dataset (CSV)
│   ├── sleep75.dta        # Dataset (Stata)
│   ├── descriptive_stats.csv
│   ├── model_comparison.csv
│   └── model[1-4]_summary.txt
└── figures/
    ├── sleep_distribution.png
    ├── sleep_vs_totwrk.png
    ├── sleep_vs_age.png
    ├── sleep_by_education.png
    ├── correlation_heatmap.png
    ├── sleep_by_demographics.png
    ├── wage_analysis.png
    ├── pairplot.png
    ├── work_composition.png
    ├── model_diagnostics.png
    ├── model_comparison.png
    └── coefficient_plots.png
```

### How to Reproduce

```bash
# 1. Clone the repository
git clone <repository-url>
cd "Extra Project"

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset
python download_data.py

# 5. Run the full analysis
python analysis.py
```

### Dependencies

- Python 3.10+
- pandas, numpy, matplotlib, seaborn, statsmodels, scipy

---

*This report was prepared as part of a Descriptive Statistics course assignment. The analysis demonstrates cross-sectional data exploration, professional data visualization, and econometric modeling techniques.*
