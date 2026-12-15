# Abstract
This study examined whether rating patterns following negative reviews could help identify unusual review activity in Amazon’s Camera & Photo category. Using the 2023 Amazon Reviews dataset, we analyzed verified-purchase reviews for products with more than 100 reviews and focused on digital cameras. We compared rating trends over time and examined follow-up ratings during the 30 days after a review rated 3 stars or lower. 

# Sample Findings
In the examples examined, a low-rated camera generally continued to receive lower ratings 30 days after a negative review, including days with a small sample reviews. 

![Rating trends after negative reviews](plots/dcams1-2.png)

# Repository Structure
├── data/
│   ├── meta.parquet
│   └── reviews_filtered.csv
├── plots/
│   ├── dcams.png
│   ├── dcams1-2.png
│   ├── dcams2.png
│   ├── dcams3.png
│   └── falseflag_plot.png
├── scripts/
│   └── explore.py
├── FinalPresentation.pdf
├── FinalProject.ipynb
├── FinalProject.pdf
└── README.md

All processes and code are documented in the FinalProject.ipynb Jupyter Notebook. It's is entirely executable with the data source files under the folder data/. There's a PDF version of the Jupyter Notebook (FinalProject.pdf) in case the code blocks are unexecutable, as well as a presentation pdf file, FinalPresentation.pdf, which is an abstract of the project and has been used in a 3min presentation during class.

# References
Amazon AI: how they detect fake reviews: https://www.aboutamazon.com/news/policy-news-views/how-ai-spots-fake-reviews-amazon 

Acquisit study on negative reviews: https://acquisit.io/blog/the-impact-of-negative-reviews-rating-on-amazon/

Data source: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

# License
This assignment code is released under MIT license.

The data sources are licensed under MIT license (https://github.com/hyp1231/AmazonReviews2023/blob/main/LICENSE)