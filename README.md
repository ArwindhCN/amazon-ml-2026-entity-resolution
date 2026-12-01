# Finding the same business in 10 million messy records

**Amazon ML Challenge 2026 · Team Runtime Terrors** (Sridharan Kannan, Arwindh C N, Raghav V S)

**In one line:** for every business in a clean list, we find all of its messy copies in two other huge lists.
Our final model scores **0.979** on data we held back for testing, and we built and ran it on a single 8 GB MacBook.

![Score by version](docs/assets/scores.svg)

## The problem in 30 seconds

There are three lists of businesses and **no shared ID** between them. List 1 (S1) is clean: each business appears
once. Lists 2 and 3 (S2, S3) hold messy copies. For every S1 business, find all its copies in S2 and S3.
There may be none, one or many.

The same business can look like this (a made-up example, not from the data):

| Record | Name | Address |
|---|---|---|
| S1 | Sunrise Traders Pvt Ltd | 12 MG Road, Salem 636007 |
| S2 (typos, abbreviations) | Sunrise Trdrs Private Limited | 12 M.G. Rd, Salem |
| S3 (Indian script, landmark) | सनराइज ट्रेडर्स | Near SBI ATM, MG Road, Salem |
| **Different business!** | Sunrise Traders Pvt Ltd | 14 MG Road, Salem |

The data deliberately contains look-alikes like the last row: same name, same street, different house number.

**Two things make it hard**
- **Messy text:** typos, abbreviations, reordered addresses, names in Indian scripts. The test set also has a country
  (France) that never appears in training.
- **Size:** 1.7 million S1 businesses against about 10 million S2/S3 records. Comparing every pair would be about
  17 trillion comparisons, so we can't do that.

**How it is scored:** F0.5 for each S1 business, then averaged. Precision counts twice as much as recall, so a
wrong match costs more than a missed one. A business with no true matches scores 1.0 only if we output nothing for it.

## How it works: four steps

```mermaid
flowchart LR
    A["Clean<br/>the text"] --> B["Shortlist<br/>likely copies"]
    B -->|"about 93M pairs"| C["Score<br/>each pair"]
    C -->|"about 7M pairs<br/>(4 per business)"| D["Decide<br/>who matches"]
    D --> E["matching_results.tsv"]
```

| Step | What it does | Everyday picture |
|---|---|---|
| **1. Clean** | Lowercase, strip accents, fix look-alike digits, and turn Indian-script words into Latin letters with a dictionary of 1,305 words learned from the training data. | Tidying messy handwriting before comparing two notes. |
| **2. Shortlist** (called *blocking*) | For each business, pull the records that share its **rarest** words. We also search backwards: for each record, which businesses look like it? | Finding a friend in a stadium by asking for the people wearing the same unusual hat, not everyone in a shirt. |
| **3. Score** | A first model throws away hopeless pairs. A second model gives each survivor a probability of being a true match, using many similarity clues plus a small language model that reads both texts together. | A quick glance to drop obvious strangers, then a careful side-by-side look at the rest. |
| **4. Decide** | Each S2/S3 record goes to its single best business. Each business then keeps the group of candidates with the best *expected* score. Sometimes that is nothing. | Not shaking hands with anyone unless you are fairly sure who they are. |

## The ideas that mattered

1. **Rare words are strong clues.** "Sunrise" tells you much more than "Traders". Ranking candidates by word rarity found
   the true match for 95.3% of true pairs within 50 candidates per business.
2. **Search both ways.** Looking from each record back to the businesses raised that to 97.1%. It also caused a bug:
   one business whose name contains "com" collected about 142,000 junk candidates. We now cap it at 20 per business.
3. **Judge a candidate against its siblings.** A candidate looks safer when it clearly beats the other candidates for
   the same business. We also count how many businesses share an address (in France 14.9% do, against about 7% in
   the training data).
4. **Let a small language model read the pair.** We fine-tuned a 22.7M-parameter model
   (`cross-encoder/ms-marco-MiniLM-L-6-v2`, Apache 2.0) on name and address pairs and used its score as one more clue
   for the final model. That lifted our held-out score from 0.9742 to 0.9794.
5. **Decide by expected score, not by a yes/no per pair.** Simplified example: three candidates with match
   probabilities 95%, 90% and 30%. Keeping the top two has an expected score of 0.91, keeping only the top one 0.77,
   and keeping all three 0.76. So we keep two.
6. **Learn the Indian-script words from the training pairs.** For true pairs whose S2 name is in an Indian script,
   the median name similarity went from 0.10 to 1.00.

## Results

| Version | What changed | Our held-out score | Public leaderboard |
|---|---|---:|---:|
| v1 | Hand-written rules | 0.799 (validation set) | – |
| v2 | First machine-learned model (LightGBM) | 0.9528 | 0.944 |
| v3 | Learned Indian-script dictionary, shared-address clues | 0.9613 | – |
| v6 | Character 3-grams, and each record picks its best business | 0.9677 | 0.956 |
| v7 | Search both ways, with the hub cap | 0.9742 | 0.967 |
| **v8** | **Plus the language-model score (final)** | **0.9794** | – |

A dash means no score was recorded. Every version, v1 to v9, is in [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md).

**How far to trust these.** We split the training data by *business* (300k train, 50k validation, 50k held out) so no
business appears on both sides. The shortlist step searched the full pool. We used the held-out set to decide whether to
keep each version, so it is slightly optimistic. The leaderboard has been 0.007 to 0.012 lower than our held-out
score. We think the unseen country France is part of the reason, but we haven't confirmed that.

## What didn't work

- Averaging three LightGBM models gave 0.9660 against 0.9661 for one. It was not worth the cost.
- Half-precision maths on the Apple GPU was slower (435 against 548 pairs per second).
- v9 searched deeper backwards and reached 0.9802 held out, but its test run did not finish, so we submitted v8.

**Where the remaining mistakes are** (v7, validation): 41.5% of the lost score is true matches that never made the
shortlist, 31.8% is candidates the model rejected, and 12.1% is wrong merges. Better shortlisting is the biggest
remaining gain.

## Built on a laptop

Everything ran on an M2 MacBook with 8 GB of RAM. The main trick was storing each blocking key as a number packed into a
sorted array, which cut peak memory from 8.6 GB to 3.7 GB. The full run takes about 11 hours, most of it
the language model. Details are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Where things are

```
code/business_entity_resolution/
  src/        all the code (cleaning, blocking, features, scoring, decision)
  README.md   exact steps, from raw data to the two output files
docs/         METHODOLOGY.md, EXPERIMENT_LOG.md, the three-day story (PDF), score chart
explore.py    our first look at the data
```

To run it you need the challenge data, which is **not** included and must not be redistributed. Put its `dataset/` folder
next to this README, then follow [code/business_entity_resolution/README.md](code/business_entity_resolution/README.md).

## Team

- **Sridharan Kannan** (team lead): data exploration, and the reverse-competition idea behind v6 and v7.
- **Arwindh C N**: the pipeline, experiments and submissions.
- **Raghav V S**: modelling review (class imbalance, tree size, blocking design).

## License

Code: [MIT](LICENSE). The pretrained cross-encoder is Apache 2.0 and is downloaded separately. The challenge data
belongs to the organisers and is not part of this repository.
