# Sales Prediction: Marketing Insights

Spend and sales are in the units used in the dataset.

## Model
Linear regression with a TV x Radio term and a square root TV term. Test R2 = 0.995, average error 0.32 sales units (40 unseen rows).

## Effect of adding 10 units, starting from the average budget
| Channel | Change in predicted sales |
|---|---|
| Radio | +1.95 |
| TV | +0.37 |
| Newspaper | none (not used by the model) |

## Recommendations
1. Move some TV budget to Radio. With the TV + Radio total unchanged (170.3), predicted sales rise from 14.74 to 18.08 when Radio is about 29% of it (now about 14%).
2. Use TV and Radio together, since each works better when the other is present.
3. Test cutting Newspaper spend. It adds little once TV and Radio are known.
4. Change budgets in steps and measure results before moving everything.

## Limitations
- The data has no target segment or platform details beyond the three channels.
- It has no dates, so a time series forecast is not possible.
- The model shows association, not proof that the spend caused the sales.
- 29% is the limit of the search: it is near the largest Radio spend in the data, so it may not be the true optimum.
