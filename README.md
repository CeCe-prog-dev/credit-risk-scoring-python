# credit-risk-scoring-python

![Python](https://img.shields.io/badge/python-3.14-blue)
![pandas](https://img.shields.io/badge/pandas-data_manipulation-150458)
![scikit-learn](https://img.shields.io/badge/scikit--learn-modeling-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

# Introduction à la modélisation du risque de crédit

Ceci est un petit projet personel pour progresser en Python 
et découvrir le scoring bancaire.

## Question
Peut-on estimer la probabilité qu'un emprunteur fasse défaut ?

## Données
German Credit (OpenML `credit-g`) : 1 000 dossiers, 30 % de défauts,
aucune valeur manquante.

## Méthode
1. Exploration des données
2. Séparation train (70 %) / test (30 %)
3. WoE et Information Value
4. Régression logistique (PD)
5. Évaluation : AUC, Gini, KS
6. Grille de score et perte attendue (PD x LGD x EAD)

## Résultats
| Compte courant | Taux de défaut |
|---|---|
| À découvert | 49,3 % |
| Solde de 0 à 200 DM | 39,0 % |
| Au moins 200 DM | 22,2 % |
| Pas de compte | 11,7 % |

Variable la plus prédictive : checking_status (l'état du compte courant). Cela signifie que l'état du compte courant permet le plus de prédir si un client est mauvais payeur ou non (IV du compte courant : 0,630)

| Échantillon | AUC | Gini | KS |
|---|---|---|---|
| Train | 0,816% | O,631% | 0,503% |
| Test | 0,795% | 0,589% | 0,497% |

![Courbe ROC](images/roc.png)
![Scores](images/scores.png)


Perte attendue (échantillon test) : … DM, soit … % de l'exposition.

## Compétences renforcées
- Python : pandas, fonctions, graphiques, scikit-learn
- Risque de crédit : PD, LGD, EAD, WoE, score

## Limites
Données anciennes, défauts surreprésentés, LGD supposée à 45 %,
un seul découpage train/test.

## Lancer le projet
    pip install -r requirements.txt
    python credit_risk.py

## Pistes d'amélioration
Validation croisée, comparaison avec un arbre de décision.
