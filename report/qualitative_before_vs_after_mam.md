# Qualitative text-to-SQL comparison — `qwen25_05b_mam_adapter` (`mam_adapter`)

## Aggregate test metrics (before vs. after fine-tuning)

| Stage | Exact match (%) | Schema executable (%) | SQLite syntax valid (%) | SQL token F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Before (untuned base)** | 3.40% | 79.00% | 87.40% | 67.24% |
| **After (`mam_adapter`)** | **77.40%** | **95.80%** | **98.20%** | **96.96%** |

## Sample predictions on held-out test queries

### Example 1
- **Schema**: `CREATE TABLE table_name_99 (home_team VARCHAR, venue VARCHAR)`
- **Question**: Which home team has the Brunswick Street Oval venue?
- **Gold SQL**: `SELECT home_team AS score FROM table_name_99 WHERE venue = "brunswick street oval"`
- **Before (Base Zero-Shot)**: `SELECT home_team FROM table_name_99 WHERE home_team = 'BRUNSWICK STREET球場'` *(Schema-Exec: True, EM: False)*
- **After (`mam_adapter`)**: `SELECT home_team FROM table_name_99 WHERE venue = "brunswick street oval"` *(Schema-Exec: True, EM: False)*

### Example 2
- **Schema**: `CREATE TABLE table_name_98 (engine VARCHAR, driver VARCHAR, tyre VARCHAR, chassis VARCHAR)`
- **Question**: Which engine was on a car with G tires, a chassis model of 003 002 004 005 006, driven by Jackie Stewart?
- **Gold SQL**: `SELECT engine FROM table_name_98 WHERE tyre = "g" AND chassis = "003 002 004 005 006" AND driver = "jackie stewart"`
- **Before (Base Zero-Shot)**: `SELECT * FROM table_name_98 WHERE engine = 'G' AND tyre = '002' AND chassis = '004' AND driver = '005' AND chassis = '006' AND engine = 'G' AND tyre = '002' AND chassis = '004' AND driver = '005' AND engine = 'G' AND tyre = '002' AND chassis = '004' AND driver = '005' AND engine = 'G' AND tyre = '002' AND chassis = '004'` *(Schema-Exec: True, EM: False)*
- **After (`mam_adapter`)**: `SELECT engine FROM table_name_98 WHERE tyre = "g" AND chassis = "003 002 004 005 006" AND driver = "jackie stewart"` *(Schema-Exec: True, EM: True)*

### Example 3
- **Schema**: `CREATE TABLE table_name_22 (losing_bonus VARCHAR, drawn VARCHAR, lost VARCHAR)`
- **Question**: What is the losing bonus with 1 draw and 13 losses?
- **Gold SQL**: `SELECT losing_bonus FROM table_name_22 WHERE drawn = "1" AND lost = "13"`
- **Before (Base Zero-Shot)**: `SELECT losing_bonus, drawn, lost FROM table_name_22 WHERE drawn = 13 AND lost = 1` *(Schema-Exec: True, EM: False)*
- **After (`mam_adapter`)**: `SELECT losing_bonus FROM table_name_22 WHERE drawn = "1" AND lost = "13"` *(Schema-Exec: True, EM: True)*

### Example 4
- **Schema**: `CREATE TABLE table_name_45 (rank INTEGER, loss VARCHAR, percentage VARCHAR)`
- **Question**: What's the rank for a team that has a percentage of 56% and a loss smaller than 4?
- **Gold SQL**: `SELECT AVG(rank) FROM table_name_45 WHERE NOT percentage = "56%" AND loss < 4`
- **Before (Base Zero-Shot)**: `SELECT rank, loss, percentage FROM table_name_45 WHERE loss < 4.0 AND percentage = 56.0` *(Schema-Exec: True, EM: False)*
- **After (`mam_adapter`)**: `SELECT SUM(rank) FROM table_name_45 WHERE loss < 4 AND percentage = "56%"` *(Schema-Exec: True, EM: False)*

### Example 5
- **Schema**: `CREATE TABLE table_name_15 (school_club_team VARCHAR, player VARCHAR)`
- **Question**: Who does jeremy evans play for?
- **Gold SQL**: `SELECT school_club_team FROM table_name_15 WHERE player = "jeremy evans"`
- **Before (Base Zero-Shot)**: `SELECT school_club_team, player FROM table_name_15 WHERE player = 'jeremy evans'` *(Schema-Exec: True, EM: False)*
- **After (`mam_adapter`)**: `SELECT school_club_team FROM table_name_15 WHERE player = "jeremy evans"` *(Schema-Exec: True, EM: True)*

### Example 6
- **Schema**: `CREATE TABLE table_name_28 (team VARCHAR, manager VARCHAR)`
- **Question**: Which team does David O'leary manage?
- **Gold SQL**: `SELECT team FROM table_name_28 WHERE manager = "david o'leary"`
- **Before (Base Zero-Shot)**: `SELECT team, manager FROM table_name_28 WHERE manager = 'David O'Leary'` *(Schema-Exec: False, EM: False)*
- **After (`mam_adapter`)**: `SELECT team FROM table_name_28 WHERE manager = "david o'leary"` *(Schema-Exec: True, EM: True)*

### Example 7
- **Schema**: `CREATE TABLE table_name_26 (division_record VARCHAR, team VARCHAR)`
- **Question**: What is the division record for the Indians?
- **Gold SQL**: `SELECT division_record FROM table_name_26 WHERE team = "indians"`
- **Before (Base Zero-Shot)**: `SELECT division_record, team FROM table_name_26 WHERE team = 'indians'` *(Schema-Exec: True, EM: False)*
- **After (`mam_adapter`)**: `SELECT division_record FROM table_name_26 WHERE team = "indians"` *(Schema-Exec: True, EM: True)*

### Example 8
- **Schema**: `CREATE TABLE table_23696862_6 (name VARCHAR, wsop_cashes VARCHAR, final_place VARCHAR)`
- **Question**: Who had 2 WSOP cashes and was 6th in final place?
- **Gold SQL**: `SELECT name FROM table_23696862_6 WHERE wsop_cashes = 2 AND final_place = "6th"`
- **Before (Base Zero-Shot)**: `SELECT name, wsop_cashes, final_place FROM table_23696862_6 WHERE name = 'John Doe' AND wsop_cashes = '1234567890' AND final_place = '6th'` *(Schema-Exec: True, EM: False)*
- **After (`mam_adapter`)**: `SELECT name FROM table_23696862_6 WHERE wsop_cashes = 2 AND final_place = "6th"` *(Schema-Exec: True, EM: True)*

