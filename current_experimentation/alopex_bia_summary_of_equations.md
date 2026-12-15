## Summary of Equations:
Let $y_{p,i}$ and $\hat{y~}_{p,i}$ be the output and target of the $i$<sup>th</sup> unit for pattern $p$ in the current mini-batch.
<hr/>

Eq. 1: $$E = \sum_p \sum_i ( {\hat{y~}}_{p,i} - y_{p,i} )^2$$
Eq. 2: $$\Delta E = E - E^*$$
Eq. 3: $$E^* = \sum_p \sum_i ( {\hat{y~}}^*_{p,i} - y^*_{p,i}(t-1) )^2$$

Eq. 3b: $$\mathrm{den}(t) = (1-\lambda) \mathrm{den}(t-1) + \lambda| \Delta E(t-1)|$$
Eq. 4: $$E_{\mathrm{ratio}}(t) = -\frac{\Delta E(t)}{\mathrm{den}(t)}$$
Eq. 5: $$p(t) = \sigma( E_{\mathrm{ratio}}(t))$$
Eq. 6: $$x_{ij}(t) = \begin{cases} x_{ij}(t-1) & \mathrm{with~probability~} p(t) \\ 
                             -x_{ij}(t-1) & \mathrm{with~probability~} 1-p(t) \\ \end{cases} $$
Eq. 7: $$w_{ij}(t) = w_{ij}(t-1) + \delta \cdot x_{ij}(t)$$
<hr/>

Eq. 8: $$w_{ij}(0) = 0 $$
Eq. 9: $$x_{ij}(0) = \mathrm{random}\{-1,1\}$$
Eq. 10: $$\Delta E(0) = \mathrm{undefined}$$
Eq. 11: $$Den(0) = \mathrm{undefined}$$

**Erratum (2026-12-15):** The exponential-moving-average decay is $1-\lambda$, not $\lambda-1$. The local re-audit of [Bia (2001), PDF p. 4, Eq. (19)](../reference/alopex-b.pdf) identifies the positive-decay smoothing recurrence; it reports inconsistent signs in Eqs. (18)/(20). The page was not independently rendered in this follow-up. The equations above describe the recovered lagged-score convention, not a verified full transcription of Bia's algorithm. The sign-repaired notebook instead incorporates the current error magnitude before scoring, with a small-denominator jump reset; it is not an implementation of this lagged denominator equation. The historical notebook retains its original erroneous source and outputs as evidence; do not interpret those runs as corrected BIA results.
