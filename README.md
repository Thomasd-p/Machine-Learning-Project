Go board game winner prediction

By Penitot Thomas, Periassamy Alain and Lin Pascal

Introduction :

The goal of our project is to predict the winner of a Go game between two AIs (Black or White), using the names of the two AIs and the board at move 60 (captures, territory and score difference). 
We tested three algorithm : Decision Tree, a KNN and an SVM.


The dataset is on Kaggle: https://www.kaggle.com/datasets/kaggle/go-gameplay

There are 12,980 games in total in JSON. We kept the 13x13 games that have a winner (12,779 games). 
sorting.py makes go_13x13_features.csv from the replays, and classification.py makes go_13x13_processed.csv (the 11,931 games that go to at least move 90).


How to run :

To run the program install the libraries and run the main script from the project folder :

py -m pip install -r requirements.txt

Then run classification.py


First it does the exploration, then it trains and tests the models. 
Figures are saved in the folder figure and tables in the folder results.

To rebuild the CSV from the dataset, you will have to download the dataset from Kaggle, and extract it and finally run sorting.py.


Small explaination : 

sorting.py reads the JSON replays and creates go_13x13_features.csv.

exploration.py does the data exploration (stats, missing values, outliers, first two figures).

classification.py does the preprocessing, tuning and evaluation of the 3 models.

And the folder figures and results contain the images and csv files made by the program.

	
Results :

On the test set (2,387 games, board at move 60):

Baseline (always predicting White): 54.4%

Decision Tree: 75.8%

KNN: 79.1%

SVM: 82.6%

The SVM was the best model on the test set, with 82.6% accuracy using the board at move 60. In cross-validation, the SVM reached 80.3% with only the AI names and 85.2% with the AI names and the board at move 90.
