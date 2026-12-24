import argparse
import text
from utils import load_filepaths_and_text
from tqdm import tqdm

if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument("--out_extension", default="cleaned")
  parser.add_argument("--text_index", default=1, type=int)
  parser.add_argument("--filelists", nargs="+", required=True)

  args = parser.parse_args()

  for filelist in args.filelists:
    print("START:", filelist)
    filepaths_and_text = load_filepaths_and_text(filelist)
    for i in tqdm(range(len(filepaths_and_text))):
      entry = filepaths_and_text[i]
      original_text = entry[args.text_index]
      lang = entry[3] # Assumes language is in the 4th column

      if lang == 'fr':
        cleaner_name = ['french_cleaners']
      elif lang == 'bbj':
        cleaner_name = ['ghomala_cleaners']
      else:
        print(f"Warning: No cleaner found for language '{lang}'. Skipping cleaning.")
        continue # Or apply a default cleaner

      cleaned_text = text._clean_text(original_text, cleaner_name)
      filepaths_and_text[i][args.text_index] = cleaned_text

    new_filelist = filelist + "." + args.out_extension
    with open(new_filelist, "w", encoding="utf-8") as f:
      f.writelines(["|".join(x) + "\n" for x in filepaths_and_text])
