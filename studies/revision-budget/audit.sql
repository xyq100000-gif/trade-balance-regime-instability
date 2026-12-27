CREATE VIEW available AS
SELECT a.target, substr(b.cutoff,1,4)||'Q'||(1+((CAST(substr(b.cutoff,6,2) AS INT)-1)/3)) AS quarter,
 a.cutoff AS initial_day, b.cutoff AS request_day,b.signal_date AS arrived,
 a.updated AS original,b.updated AS proposal,(a.signal_date='' AND b.signal_date<>'') AS fresh,
 abs(b.updated-a.updated) AS magnitude
FROM issues a JOIN issues b ON a.target=b.target WHERE a.day=28 AND b.day=30;
-- First eligible correction in issue-date quarter; no future month is examined.
CREATE VIEW picks AS
WITH flags AS (
 SELECT a.*,r.policy,r.threshold,r.capped,(fresh AND magnitude>=r.threshold) AS eligible
 FROM available a CROSS JOIN rules r
), ledger AS (
 SELECT *,sum(eligible) OVER (PARTITION BY policy,quarter ORDER BY target
 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS used FROM flags)
SELECT target,quarter,policy,threshold,original,proposal,magnitude,fresh,
 eligible AND (NOT capped OR used=1) AS revise FROM ledger;
CREATE VIEW scored AS
SELECT p.*, abs(p.original-t.first) AS base_error,
 abs((CASE WHEN revise THEN proposal ELSE original END)-t.first) AS error,
 abs(proposal-t.first) AS day30_error
FROM picks p JOIN issues t ON t.target=p.target AND t.day=28;
