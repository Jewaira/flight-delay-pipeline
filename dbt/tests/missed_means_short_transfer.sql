-- A connection can only be "missed" if both flights flew and the real transfer time
-- was under the minimum; a "made" connection must have had enough time.
select connection_id, status, actual_transfer_minutes
from {{ ref('fct_connections') }}
where (status = 'missed' and (not both_operated or actual_transfer_minutes >= {{ var('min_transfer_minutes', 15) }}))
   or (status = 'made'   and actual_transfer_minutes <  {{ var('min_transfer_minutes', 15) }})
