# Word list

The settings "prefer words from the list" and "only words from the list" use the file
`lexicon/sorani_hword_words.txt` (UTF-8, one word per line). It is not included in the repository.

To use the words of the Sorani-HWord dataset, download the dataset
(https://doi.org/10.17632/dmpvgbtbs4.1) and run:

```bash
python tools/build_lexicon.py --manifest "<Sorani-HWord>/images_grayscale/manifest.csv"
```

This writes the 9,034 distinct words of the manifest to `lexicon/sorani_hword_words.txt`. You can also use your own
word list: any UTF-8 text file with one word per line, saved under that name. Words are normalised in the same way as
the training labels; words with characters outside the 33 Sorani letters are skipped.
