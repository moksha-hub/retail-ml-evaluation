-- Gross positive sales, GBP. Exclude cancellations and the partial boundary weeks.
WITH weekly AS (
 SELECT date_trunc('week', InvoiceDate)::DATE AS week_start, Country AS market,
        round(sum(Quantity * UnitPrice::DECIMAL(18,4)),2) AS revenue,
        count(DISTINCT InvoiceNo) AS orders
 FROM transactions
 WHERE Quantity > 0 AND UnitPrice > 0 AND upper(InvoiceNo::VARCHAR) NOT LIKE 'C%'
 AND InvoiceDate >= DATE '2010-12-06' AND InvoiceDate < DATE '2011-12-05'
 GROUP BY 1,2
)
SELECT a.week_start, a.market, a.revenue, a.orders, b.revenue AS previous,
       round(100*(a.revenue-b.revenue)/b.revenue,1) AS growth
FROM weekly a JOIN weekly b ON a.market=b.market AND a.week_start=b.week_start+7
WHERE b.revenue > 0 ORDER BY 1,2
