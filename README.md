# Volume Gainer Breakout scanner

Live page: https://dheeraj-dev247.github.io/vgb-scanner/

Each weekday after 9:31 IST, run **Actions → Daily scan → Run workflow**. It finds the F&O stock with the most unusual
volume in 9:15–9:30, works out the 15-minute breakout entry, the stop (middle of the range) and quantities, and
publishes the page. Run it again after 3:20 to record how the trade ended.

Rules: one trade a day in the top relative-volume F&O stock (price ≥ ₹50); buy above the 15-minute high if it is above
its open at 9:30, sell below the low if below; stop at the middle of the range; cancel if not filled by 11:00; exit 3:20.

Data: Yahoo Finance 5-minute candles, which can be delayed or differ from Kite. Check levels on your broker chart before
ordering. Not financial advice.
