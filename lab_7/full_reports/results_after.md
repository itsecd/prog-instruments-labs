## Сокращенный вывод `cProfile`
```
         762207 function calls (761780 primitive calls) in 0.839 seconds

   Ordered by: internal time

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        1    0.261    0.261    0.771    0.771 clean_csvs.py:90(clean_csv)
   100000    0.197    0.000    0.333    0.000 clean_csvs.py:55(clean_cell)
       10    0.073    0.007    0.073    0.007 {method 'writerows' of '_csv.writer' objects}
   111639    0.042    0.000    0.042    0.000 {method 'append' of 'list' objects}
   100083    0.041    0.000    0.041    0.000 {method 'replace' of 'str' objects}
```


## Полный вывод `memory_profile`
```
Filename: clean_csvs.py

Line #    Mem usage    Increment  Occurrences   Line Contents
=============================================================
    89     30.8 MiB     30.8 MiB           1   @profile
    90                                         def clean_csv(
    91                                             file_path: Path,
    92                                             output_path: Path,
    93                                             input_delimiter: str = ";",
    94                                             output_delimiter: str = ",",
    95                                             encoding: str = "utf-8"
    96                                         ) -> int:
    97                                             """
    98                                             Clean a CSV file by processing each cell and handling multiline values.
    99                                         
   100                                             Args:
   101                                                 file_path: Path to the input CSV file.
   102                                                 output_path: Path to write the cleaned CSV file.
   103                                                 input_delimiter: Delimiter used in the input file. Defaults to ";".
   104                                                 output_delimiter: Delimiter to use in the output file. Defaults to ",".
   105                                                 encoding: File encoding. Defaults to "utf-8".
   106                                         
   107                                             Returns:
   108                                                 Number of rows processed.
   109                                         
   110                                             Raises:
   111                                                 FileNotFoundError: If the input file doesn't exist.
   112                                                 PermissionError: If there's no permission to read/write files.
   113                                                 csv.Error: If there's an issue parsing the CSV.
   114                                             """
   115     30.8 MiB      0.0 MiB           1       rows_processed = 0
   116     30.8 MiB      0.0 MiB           1       batch: List[List[str]] = []
   117     30.8 MiB      0.0 MiB           1       batch_size = 1000
   118                                         
   119                                             with (
   120     31.8 MiB      0.0 MiB           2           open(file_path, "r", encoding=encoding) as infile,
   121     31.8 MiB      0.0 MiB           2           open(output_path, "w", encoding=encoding, newline="") as outfile,
   122                                             ):
   123     30.8 MiB      0.0 MiB           1           reader = csv.reader(infile, delimiter=input_delimiter)
   124     30.8 MiB      0.0 MiB           1           writer = csv.writer(outfile, delimiter=output_delimiter)
   125                                         
   126     30.8 MiB      0.0 MiB           1           header = next(reader)
   127     30.8 MiB      0.0 MiB           1           while header and header[-1] == "":
   128                                                     header.pop()
   129     30.8 MiB      0.0 MiB           1           column_count = len(header)
   130     30.8 MiB      0.0 MiB           1           writer.writerow(header)
   131                                         
   132     30.8 MiB      0.0 MiB           1           current_row: List[str] = []
   133     30.8 MiB      0.0 MiB           1           multiline_cell: Optional[str] = None
   134                                         
   135     31.8 MiB      0.5 MiB       10001           for row in reader:
   136     31.8 MiB      0.0 MiB       10000               while row and row[-1] == "":
   137                                                         row.pop()
   138                                         
   139     31.8 MiB      0.0 MiB      110000               for cell in row:
   140     31.8 MiB      0.0 MiB      100000                   if multiline_cell is not None:
   141                                                             multiline_cell = f"{multiline_cell} {cell}"
   142                                                             if cell.endswith("'"):
   143                                                                 current_row.append(multiline_cell)
   144                                                                 multiline_cell = None
   145     31.8 MiB      0.0 MiB      100000                   elif cell.startswith("N'") and not cell.endswith("'"):
   146                                                             multiline_cell = cell
   147                                                         else:
   148     31.8 MiB      0.1 MiB      100000                       current_row.append(cell)
   149                                         
   150     31.8 MiB      0.0 MiB       20000               while len(current_row) >= column_count:
   151     31.8 MiB      0.3 MiB      110000                   batch.append([clean_cell(cell) for cell in current_row[:column_count]])
   152     31.8 MiB      0.0 MiB       10000                   del current_row[:column_count]
   153     31.8 MiB      0.0 MiB       10000                   rows_processed += 1
   154                                         
   155     31.8 MiB      0.0 MiB       10000                   if len(batch) >= batch_size:
   156     31.8 MiB      0.0 MiB          10                       writer.writerows(batch)
   157     31.8 MiB      0.0 MiB          10                       batch.clear()
   158                                         
   159     31.8 MiB      0.0 MiB           1           if current_row:
   160                                                     cleaned_row = [clean_cell(cell) for cell in current_row]
   161                                                     if len(cleaned_row) < column_count:
   162                                                         cleaned_row.extend([""] * (column_count - len(cleaned_row)))
   163                                                     batch.append(cleaned_row)
   164                                                     rows_processed += 1
   165                                         
   166     31.8 MiB      0.0 MiB           1           if batch:
   167                                                     writer.writerows(batch)
   168                                         
   169     31.8 MiB      0.0 MiB           1       return rows_processed
```