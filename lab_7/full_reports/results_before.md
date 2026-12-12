## Сокращенный вывод `cProfile`
```
         1452463 function calls (1452026 primitive calls) in 0.698 seconds

   Ordered by: internal time

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
   100000    0.122    0.000    0.488    0.000 clean_csvs.py:43(clean_cell)
        1    0.103    0.103    0.661    0.661 clean_csvs.py:82(clean_csv)
   200000    0.101    0.000    0.316    0.000 __init__.py:183(sub)
   200000    0.100    0.000    0.100    0.000 {method 'sub' of 're.Pattern' objects}
   200031    0.078    0.000    0.119    0.000 __init__.py:330(_compile)
```

## Полный вывод `memory_profile`
```
Filename: clean_csvs.py

Line #    Mem usage    Increment  Occurrences   Line Contents
=============================================================
    93     30.6 MiB     30.6 MiB           1   @profile
    94                                         def clean_csv(
    95                                             file_path: Path,
    96                                             output_path: Path,
    97                                             input_delimiter: str = ";",
    98                                             output_delimiter: str = ",",
    99                                             encoding: str = "utf-8"
   100                                         ) -> int:
   101                                             """
   102                                             Clean a CSV file by processing each cell and handling multiline values.
   103                                         
   104                                             Args:
   105                                                 file_path: Path to the input CSV file.
   106                                                 output_path: Path to write the cleaned CSV file.
   107                                                 input_delimiter: Delimiter used in the input file. Defaults to ";".
   108                                                 output_delimiter: Delimiter to use in the output file. Defaults to ",".
   109                                                 encoding: File encoding. Defaults to "utf-8".
   110                                         
   111                                             Returns:
   112                                                 Number of rows processed.
   113                                         
   114                                             Raises:
   115                                                 FileNotFoundError: If the input file doesn't exist.
   116                                                 PermissionError: If there's no permission to read/write files.
   117                                                 csv.Error: If there's an issue parsing the CSV.
   118                                             """
   119     30.6 MiB      0.0 MiB           1       rows_processed = 0
   120                                         
   121     39.2 MiB      0.0 MiB           2       with open(file_path, "r", encoding=encoding) as infile:
   122     30.7 MiB      0.0 MiB           1           reader = csv.reader(infile, delimiter=input_delimiter)
   123                                         
   124                                                 # Read header and determine column count
   125                                                 # Strip trailing empty columns caused by trailing delimiters
   126     30.7 MiB      0.0 MiB           1           header = next(reader)
   127     30.7 MiB      0.0 MiB           1           while header and header[-1] == "":
   128                                                     header.pop()
   129     30.7 MiB      0.0 MiB           1           column_count = len(header)
   130     30.7 MiB      0.0 MiB           1           rows: List[List[str]] = []
   131     30.7 MiB      0.0 MiB           1           current_row: List[str] = []
   132     30.7 MiB      0.0 MiB           1           multiline_cell: Optional[str] = None
   133     30.7 MiB      0.0 MiB           1           temp_row: List[str] = []
   134                                         
   135     39.2 MiB      2.9 MiB       10001           for row in reader:
   136     39.2 MiB      0.1 MiB       10000               temp_row = []
   137                                         
   138     39.2 MiB      0.6 MiB      110000               for cell in row:
   139                                                         # Handle multiline cells that start with N' and don't end with '
   140     39.2 MiB      0.0 MiB      100000                   if multiline_cell is not None:
   141                                                             multiline_cell += f" {cell}"
   142                                                             if cell.endswith("'"):
   143                                                                 temp_row.append(multiline_cell)
   144                                                                 multiline_cell = None
   145     39.2 MiB      0.0 MiB      100000                   elif cell.startswith("N'") and not cell.endswith("'"):
   146                                                             multiline_cell = cell
   147                                                         else:
   148     39.2 MiB      0.6 MiB      100000                       temp_row.append(cell)
   149                                         
   150                                                     # Strip trailing empty cells caused by trailing delimiters
   151     39.2 MiB      0.0 MiB       10000               while temp_row and temp_row[-1] == "":
   152                                                         temp_row.pop()
   153                                         
   154                                                     # Build row until we have enough columns
   155     39.2 MiB      0.2 MiB       10000               current_row.extend(temp_row)
   156                                         
   157     39.2 MiB      0.0 MiB       10000               if len(current_row) >= column_count:
   158     39.2 MiB      3.9 MiB      110000                   cleaned_row = [clean_cell(cell) for cell in current_row[:column_count]]
   159     39.2 MiB      0.3 MiB       10000                   rows.append(cleaned_row)
   160     39.2 MiB      0.0 MiB       10000                   current_row = current_row[column_count:]  # Keep overflow for next row
   161     39.2 MiB      0.0 MiB       10000                   rows_processed += 1
   162                                         
   163                                                 # Handle remaining data
   164     39.2 MiB      0.0 MiB           1           if current_row:
   165                                                     cleaned_row = [clean_cell(cell) for cell in current_row]
   166                                                     # Pad with empty strings if needed
   167                                                     if len(cleaned_row) < column_count:
   168                                                         cleaned_row.extend([""] * (column_count - len(cleaned_row)))
   169                                                     rows.append(cleaned_row)
   170                                                     rows_processed += 1
   171                                         
   172                                             # Write cleaned data
   173     39.2 MiB      0.0 MiB           2       with open(output_path, "w", encoding=encoding, newline="") as outfile:
   174     39.2 MiB      0.0 MiB           1           writer = csv.writer(outfile, delimiter=output_delimiter)
   175     39.2 MiB      0.0 MiB           1           writer.writerow(header)
   176     39.2 MiB      0.0 MiB           1           writer.writerows(rows)
   177                                         
   178     39.2 MiB      0.0 MiB           1       return rows_processed
```