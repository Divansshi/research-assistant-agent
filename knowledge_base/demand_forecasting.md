# Demand Forecasting

Demand forecasting estimates how much of each product customers will want in a future period. Forecasts drive purchasing, production planning, staffing and safety stock levels, so even a small improvement in accuracy can reduce both stockouts and excess inventory.

## Classical methods

Simple methods are still widely used because they are cheap and easy to explain. A moving average predicts the next period as the average of the last few periods. Exponential smoothing gives more weight to recent periods, controlled by a smoothing factor between 0 and 1. Holt-Winters exponential smoothing adds a trend component and a seasonal component, which suits products with yearly or weekly patterns. ARIMA models capture patterns in the series itself and are common in statistics packages.

## Machine learning methods

Machine learning models such as gradient-boosted trees can use many inputs at once: past sales, price changes, promotions, public holidays, weather and stock availability. They are good at learning how these factors interact across thousands of products. Deep learning models for time series can also learn shared patterns across many related products. The trade-off is that ML models need more data, more engineering and careful monitoring, and they are harder to explain to planners.

## Measuring forecast accuracy

Common accuracy measures are MAE (mean absolute error, the average size of the error in units), MAPE (mean absolute percentage error, the average error as a percentage of actual demand) and bias (whether the forecast is consistently too high or too low). MAPE is easy to read but behaves badly when actual demand is close to zero, so slow-moving items are often judged with MAE or weighted measures instead.

## Practical advice

Forecast at the level decisions are made, for example by product and warehouse per week. Keep a simple baseline model to compare against, because a complex model that cannot beat a moving average is not worth running. Let planners override forecasts when they know something the model doesn't, such as a large one-off customer order, and track whether those overrides improve accuracy.
