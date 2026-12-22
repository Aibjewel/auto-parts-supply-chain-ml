-- Count purchase-order lines by order month and supplier.
-- Missing receipts remain unknown, not on time; the denominator includes only received lines.
SELECT substr(order_date, 1, 7) AS order_month,
       supplier_id,
       COUNT(*) AS order_lines,
       SUM(CASE WHEN received_date IS NULL THEN 1 ELSE 0 END) AS unknown_lines,
       SUM(CASE WHEN received_date <= promised_date THEN 1 ELSE 0 END) AS on_time_lines,
       SUM(CASE WHEN received_date > promised_date THEN 1 ELSE 0 END) AS late_lines,
       1.0 * SUM(CASE WHEN received_date <= promised_date THEN 1 ELSE 0 END)
           / NULLIF(COUNT(received_date), 0) AS on_time_rate
FROM orders
GROUP BY order_month, supplier_id
ORDER BY order_month, supplier_id;
