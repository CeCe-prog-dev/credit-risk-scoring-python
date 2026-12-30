# -*- coding: utf-8 -*-
"""Mini-projet : modélisation du risque de crédit (German Credit).
Perte attendue : EL = PD x LGD x EAD
Cette petite modélisation de risque de crédit répond à trois questions de banque : 
1) Quelle est la probabilité de défaut d'un client (PD) ?
2) Comment noter un client (scoring) ?
3) Combien la banque s'attend-elle à perdre si un client fait défaut (LGD) ?'
    Pour se faire, importons un jeu de données de clients ainsi que leurs historique bancaire :
"""
#%% 1. Imports et données
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml #importe des jeux de données publiques
from sklearn.model_selection import train_test_split  #sépare les données en deux échantillons
from sklearn.linear_model import LogisticRegression #Modèle utilisé 
from sklearn.metrics import roc_auc_score, roc_curve  #mesure les performances

#On observe les caracthéristiques de nos clients
data = fetch_openml("credit-g", version=1, as_frame=True)  # crée un dataframe avec les données publiques sur les clients
df = data.frame.copy() #On créer une copie du dataframe
df["defaut"] = (df.pop("class") == "bad").astype(int)  #transforme la colonne "class" en "defaut". Si le client est mauvais payeur, alors dans la colonne, defaut=1. Sinon, defaut=0

#%% 2. Exploration
print(df.shape)
print(df.isna().sum().sum(), "valeurs manquantes")
print(f"Taux de défaut : {df['defaut'].mean():.1%}") #La moyenne des 0 et des 1 de la colonne "defaut" revient à nous donner le taux de défaut ( donc la moyenne des 1 dans la colonne ). Le taux de défaut est affiché en pourcentage (:.1%)
libelles = {           #état du compte courant
    "0<=X<200": "Solde de 0 à 200 DM",
    "<0": "A découvert",
    ">=200": "Solde d'au moins 200 DM ou salaire domicilié",
    "no cheking": "Pas de compte courant",
}
taux = df.groupby("checking_status", observed=True)["defaut"].mean() #Calcule le taux de défaut selon l'état du compte courant (checking_status)
#On cherche à savoir si l'état du compte courant d'un client a un impact sur sa capacité de remboursement d'un prêt
taux = taux.rename(index=libelles).sort_values(ascending=False) #On renome les 'checking_status' selon leurs libélés
print(taux)

#%% 3. Séparation apprentissage / test
# Variables sensibles exclues (sexe/situation familiale, nationalité, âge)
X = df.drop(columns=["defaut", "personal_status", "foreign_worker", "age"]) #On cache la colonne 'defaut' afin que le modèle puisse essayer de prédire si le client est mauavais payeur. L'âge, le sexe et le statut de travailleur est aussi caché pour éviter la discrimination
y = df["defaut"] #La variable à trouver est donc 'defaut'
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42)


#%% 4. WoE et Information Value (calculés sur le train uniquement)
#Ici, on va transformer chaque information sur le client en un nombre qui mesure son risque de défaut.
# WoE (Weight of Evidence) = ln(% bons / % mauvais) par classe ; IV = pouvoir prédictif. On compare ou se trouvent les bons payeurs et les mauavais.
#On cherche à savoir si une variable entière sert à distinguer les bons des mauavais payeurs (IV).
def decouper(serie, bornes):
    if bornes is None:                       #Si il n'y a pas de borne, la variable devient qualitaive.
        return serie.astype(str)
    return pd.cut(serie, bornes).astype(str) #Si il y a une borne, la variable et numérique.On découpe le nombre en intervalle.

def calculer_woe(serie, cible):
    bornes = None
    if pd.api.types.is_numeric_dtype(serie):
        _, bornes = pd.qcut(serie, 5, retbins=True, duplicates="drop") #5 groupes d'effectifs proches se créent et on renvoie leurs bornes
        bornes[0], bornes[-1] = -np.inf, np.inf  #les extrémités des bornes
    t = pd.crosstab(decouper(serie, bornes), cible) + 0.5  # Compte les bons et les mauavais par classes. Le +0,5 évite ln(0)
    bons, mauvais = t[0] / t[0].sum(), t[1] / t[1].sum()
    woe = np.log(bons / mauvais)
    iv = ((bons - mauvais) * woe).sum()
    return bornes, woe, iv

regles = {col: calculer_woe(X_train[col], y_train) for col in X_train} #Applique la fonction à chaque colonnes du train
iv = pd.Series({c: r[2] for c, r in regles.items()}).sort_values(ascending=False) #classe les variables par leurs IV
print(iv.round(3))
variables = iv[iv > 0.02].index.tolist()

def transformer(X):  #Remplace chaque valeurpar le WoE de sa classe
    res = {}
    for col in variables:
        bornes, woe, _ = regles[col]
        res[col] = decouper(X[col], bornes).map(woe).fillna(0).astype(float)
    return pd.DataFrame(res, index=X.index)

W_train, W_test = transformer(X_train), transformer(X_test) #Transforme les deux échantillons avec les règles du train

#%% 5. Modèle de PD : régression logistique
modele = LogisticRegression(max_iter=1000)  #Créer le modèle avec plus de 1000 itérations
modele.fit(W_train, y_train)
pd_train = modele.predict_proba(W_train)[:, 1]
pd_test = modele.predict_proba(W_test)[:, 1]
print(pd.Series(modele.coef_[0], index=variables).round(2))  # attendus < 0

#%% 6. Évaluation : AUC, Gini, KS
for nom, vrai, proba in [("Train", y_train, pd_train), ("Test", y_test, pd_test)]: #Fait les même calculs pour le train et pour le test
    auc = roc_auc_score(vrai, proba)  #Probabilité qu'un défaut ai une PD plus forte qu'un bon payeur
    fpr, tpr, _ = roc_curve(vrai, proba)
    print(f"{nom} : AUC={auc:.3f}  Gini={2*auc-1:.3f}  KS={(tpr-fpr).max():.3f}")

fpr, tpr, _ = roc_curve(y_test, pd_test)
plt.figure()
plt.plot(fpr, tpr, label="Modèle")
plt.plot([0, 1], [0, 1], "--", label="Hasard")
plt.xlabel("Taux de faux positifs")
plt.ylabel("Taux de vrais positifs")
plt.title("Courbe ROC (test)")
plt.legend()
plt.show()

#%% 7. Grille de score
# 600 points = cote de 50 bons pour 1 mauvais ; +20 points = cote doublée
facteur = 20 / np.log(2)
offset = 600 - facteur * np.log(50)
score = offset + facteur * np.log((1 - pd_test) / pd_test)

plt.figure()
for classe, nom in [(0, "Bons payeurs"), (1, "Défauts")]:
    plt.hist(score[y_test == classe], bins=25, alpha=0.6, label=nom)
plt.xlabel("Score")
plt.legend()
plt.show()

#%% 8. Perte attendue et seuil d'acceptation
LGD = 0.45                                   # hypothèse simplificatrice
res = pd.DataFrame({"PD": pd_test, "EAD": X_test["credit_amount"],
                    "defaut": y_test})
res["EL"] = res["PD"] * LGD * res["EAD"]
print(f"Perte attendue : {res['EL'].sum():,.0f} DM "
      f"({res['EL'].sum() / res['EAD'].sum():.1%} de l'exposition)")

for seuil in [0.1, 0.2, 0.3, 0.5]:
    acc = res[res["PD"] < seuil]
    print(f"PD < {seuil:.0%} : {len(acc)/len(res):.0%} acceptés, "
          f"défaut observé {acc['defaut'].mean():.1%}")
