import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

#Projet de credit scoring : construction d’un modèle de régression logistique pour estimer la probabilité de défaut (PD). Mise en place de classes de risque, d’un seuil de décision bancaire et évaluation de la qualité des décisions (erreurs de type I et II).

path= r"C:\Users\HP\Downloads\application_train.csv"
df = pd.read_csv(path)
print("Dimensions are :",df.shape)
df.head()

print(df["TARGET"].value_counts())
print("En pourcentage:")
print(df["TARGET"].value_counts(normalize=True)*100)
#La majorité des clients remboursent,Le risque existe mais reste minoritaire
#The dataset is highly imbalanced, with a low default rate, which reflects real-world credit portfolios.


#quels profils de clients sont les plus risque ?
#caculons lage puisque cest negatif et en jour
df["AGE"] = -df["DAYS_BIRTH"] / 365
table_stats= df.groupby("TARGET")[["AGE","AMT_INCOME_TOTAL", "AMT_CREDIT"]].mean()
print("the mean per group's risk: ")
print(table_stats)

df[df["TARGET"]==0]["AGE"].hist(alpha=0.5, bins=50,label="no default")
df[df["TARGET"]==1]["AGE"].hist(alpha=0.5, bins=50,label="default")
plt.xlabel("Age")
plt.ylabel("frequency")
plt.legend()
plt.title("distribution of age based on credit")
plt.show()
#Les clients plus jeunes ont souvent une situation professionnelle et financière moins stable → risque plus élevé.
#Un revenu plus faible réduit la capacité de remboursement.
#Credit risk is driven by a combination of factors, not solely by the loan amount.
#Descriptive statistics show that defaulting clients are on average younger, have slightly lower income, while the average credit amount alone does not fully explain default risk.


#ANALYSE GRAPHIQUE EDA

#pour l'age
import matplotlib.pyplot as plt

plt.figure()
df[df["TARGET"] == 0]["AGE"].hist(bins=40, alpha=0.5)
df[df["TARGET"] == 1]["AGE"].hist(bins=40, alpha=0.5)

plt.xlabel("Age")
plt.ylabel("Nombre de clients")
plt.title("Distribution de l'âge selon le défaut")
plt.legend(["No default", "Default"])
plt.show()
#Les clients plus jeunes présentent un risque de défaut plus élevé, probablement en raison d’une situation professionnelle moins stable, d’un historique de crédit plus court et d’une capacité d’épargne plus limitée.
#The age distribution shows that defaulting clients are more concentrated among younger age groups, while older clients exhibit a significantly lower default frequency.




#pour le revenu
plt.figure()
df [df["TARGET"] == 0]["AMT_INCOME_TOTAL"].hist(bins=50, alpha=0.5)
df[df["TARGET"] == 1]["AMT_INCOME_TOTAL"].hist(bins=50, alpha=0.5)
plt.xlabel("Revenu total")
plt.ylabel("Nombre de clients")
plt.title("Distribution du revenu selon le défaut")
plt.legend(["No default", "Default"])
plt.show()
#La distribution du revenu est fortement asymétrique à droite, avec quelques valeurs extrêmes très élevées, ce qui est courant dans les données de revenu.
#on peut utiliser le log pour voir mieux la distribution

df["LOG_INCOME"]=np.log(df["AMT_INCOME_TOTAL"]+1)
plt.figure()
df[df["TARGET"] == 0]["LOG_INCOME"].hist(bins=40, alpha=0.5)
df[df["TARGET"] == 1]["LOG_INCOME"].hist(bins=40, alpha=0.5)
plt.xlabel("Log(Revenu)")
plt.ylabel("Nombre de clients")
plt.title("Distribution du log-revenu selon le défaut")
plt.legend(["No default", "Default"])
plt.show()
#After logarithmic transformation, income distribution shows that defaulting clients are concentrated among lower income levels, confirming the protective role of income against credit risk.


#pour le credit
plt.figure()
df[df["TARGET"] == 0]["AMT_CREDIT"].hist(bins=40, alpha=0.5)
df[df["TARGET"] == 1]["AMT_CREDIT"].hist(bins=40, alpha=0.5)

plt.xlabel("Montant du crédit")
plt.ylabel("Nombre de clients")
plt.title("Distribution du crédit selon le défaut")
plt.legend(["No default", "Default"])
plt.show()
#The credit amount alone does not explain default risk. Defaulting clients are mostly concentrated in low to medium loan amounts, suggesting that credit risk is driven by borrowers’ financial capacity rather than loan size.
#utiliser le log
df["LOG_CREDIT"]=np.log(df["AMT_CREDIT"]+1)
plt.figure()
df[df["TARGET"] == 0]["LOG_CREDIT"].hist(bins=40, alpha=0.5)
df[df["TARGET"] == 1]["LOG_CREDIT"].hist(bins=40, alpha=0.5)
plt.xlabel("Log(Revenu)")
plt.ylabel("Nombre de clients")
plt.title("Distribution du log-crédit selon le défaut")
plt.legend(["No default", "Default"])
plt.show()



#PASSONS AU MODELE LOGISTIQUE
X= df[["AGE","LOG_INCOME","LOG_CREDIT"]]
y=df["TARGET"]

from sklearn.linear_model import LogisticRegression
model=LogisticRegression(max_iter=1500)
model.fit(X,y) #Le modèle a appris une relation statistique entre X et TARGET.

#ON VA LIRE LES COEFFICIENTS
coeffs= pd.DataFrame(
    {"Variables": X.columns,
     "coefficients": model.coef_[0] #sont les coeffs estime
     })
print(coeffs)
#Quand l’âge augmente, la probabilité de défaut diminue.Les clients plus âgés sont plus stables,Ils ont plus d’expérience financière
#Le revenu est le facteur protecteur principal,Plus la capacité de remboursement est élevée, moins il y a de défaut
#Le montant du crédit seul ne crée pas le risque,Mais à caractéristiques identiques, plus de dette = un peu plus de pression financière
#Credit risk is mainly driven by borrowers’ income and age, while the loan amount plays a secondary role once financial capacity is controlled for.


#CALCULONS LA PROBABILITE DE DEFAUT
df["PD"]=model.predict_proba(X)[:,1]#tous les clients de loa prem colonne TARGET
table_pd=df[["AGE","LOG_INCOME","LOG_CREDIT","TARGET","PD"]].head(10)# chaque client aura une probanbilite entre 0 et 1
print(table_pd)


#CLASSONS LES CLIENTS PAR RISQUE
df["RISK_CLASS"]=pd.qcut(df["PD"],q=5,labels=["Très faible","Faible","Moyen","Élevé","Très élevé"])
#REGROUPONS ET LETS SEE TAUX DE DEFAUT PAR CLASSE
df.groupby("RISK_CLASS")["TARGET"].mean()
#CREANS UN SEUIL DE DECISIONS BANQUAIRE
df["ACCEPTED"]=(df["PD"]<0.1).astype(int)
df["DECISION"]=df["ACCEPTED"].map({
    1:"ACCEPTED",
    0:"REFUSED"
})
table_pd=df[["AGE","LOG_INCOME","LOG_CREDIT","TARGET","PD","DECISION"]].head(10)
print(table_pd)
#donc Client 1 → 11.07% de risque → Très élevé et pour Client 3 → 7.25% → Très faible
#Pour chaque client, j’ai estimé une probabilité individuelle de défaut (PD) et je l’ai convertie en une classe de risque exploitable pour la décision bancaire



#ON VA ANALYSER SI LA DECISIONS PRISE ETAIT BONNE OU MAUVAISE
df["DECISION_REVIEW"]=(
    ((df["DECISION"] == "ACCEPTED") & (df["TARGET"]==0))| #bon client
    ((df["DECISION"]=="REFUSED") & (df["TARGET"]==1)) #mauvais client
).astype(int)

table_pd=df[["AGE","LOG_INCOME","LOG_CREDIT","TARGET","PD","DECISION","DECISION_REVIEW"]].head(10)
print(table_pd)
#nos decisions etaient en general correctes


#CROSSTAB POUR COMPARAISON: BONNE DECISION OU NON
crosstable=pd.crosstab(df["TARGET"], df["DECISION"],rownames=["Réalité (TARGET)"],colnames=["Décision banque (DECISION)"])
print(crosstable)
#60 022 opportunités perdues (clients solvables refusés)
#17039 qui nous a mis en une situation dangereuse = pertes potentielles

#Le modèle de scoring permet d’identifier une majorité de clients solvables et d’éviter une partie des défauts.
#Cependant, un nombre non négligeable de clients à risque est encore accepté, ce qui expose la banque à des pertes potentielles.
#Le choix du seuil de décision joue donc un rôle crucial dans l’arbitrage entre risque et rentabilité.


#PROFIT DE BANQUE QUI DEPENDS DE SES DECISIONS
def profit(row):
    if row["TARGET"] == 0 and row["DECISION"] == "ACCEPTED":
        return 10000
    elif row["TARGET"] == 1 and row["DECISION"] == "ACCEPTED":
        return -50000
    elif row["TARGET"] == 0 and row["DECISION"] == "REFUSED":
        return -5000
    else:  # TARGET=1 et REFUSED
        return 0

df["PROFIT"] = df.apply(profit, axis=1)
print(df[["AGE","LOG_INCOME","LOG_CREDIT","TARGET","PD","DECISION","PROFIT"]].head(10))

print(df["PROFIT"].sum())
print(df.groupby("DECISION")["PROFIT"].sum()) # pour savoir combien rapporte les acceptes
#ACCEPTED:Génère +1,374 milliard→ Les bons clients acceptés rapportent beaucoup
#REFUSED: Coût -300 millions→ Perte d’opportunité (clients bons mais refusés)

#La banque est globalement rentable, mais elle est trop prudente → elle refuse certains clients qui auraient rapporté de l’argent

#essayon de trouver le seuil PD qui maximise le profit (puisque before we used 10 %)
seuils= np.linspace(0.02,0.25,40)
profits=[]
for s in seuils :
            #notre decision selon le seuil
            decision = np.where(df["PD"]<s,"ACCEPTED","REFUSED")
            #CALCULONS LE PROFIT POUR VOIR
            profit=np.where(
                (decision=="ACCEPTED")&(df["TARGET"]==0), 10000,
                np.where(
                    (decision=="ACCEPTED")&(df["TARGET"]==1), -50000,
                np.where(
                    (decision=="REFUSED")&(df["TARGET"]==0), -5000, 0 ))


            ).sum()
            profits.append(profit)

    #trouver le meilleur seuil
best_index=np.argmax(profits)
best_seuils=seuils[best_index]
best_profits=profits[best_index]
print("seuil optimal est : ", round(best_seuils,4))
print("profits optimal est : ", round(best_profits,4))

#visualisons ceci
plt.plot(seuils,profits)
plt.xlabel("Seuil de PD")
plt.ylabel("Profit total")
plt.title("Profit total en fonction du seuil de décision")
plt.show()

#ajoutons la ligne vertical qui show le seuil et profit maximal
plt.plot(seuils,profits)
plt.axvline(best_seuils,color= 'red',linestyle="dashed", label="seuil optimal ")
plt.legend()
plt.show()

# qui nou sodnne qu ele suil optimal est 16.74% et non pas 10 % qu'on a choisi au debut qui signifie que La banque était trop prudente avec 10%.
# Elle peut accepter davantage de clients sans réduire le profit.

#The profit-maximization analysis shows that the optimal decision threshold is approximately 16.7%.
#This indicates that the initial threshold of 10% was too conservative, limiting profitability by rejecting potentially profitable clients.
#Increasing the threshold improves profitability without significantly increasing default losses.




# CONCLUSION
#Ce projet avait pour objectif de développer un système de scoring du risque de crédit afin d’estimer la Probabilité de Défaut (PD) des clients via une régression logistique.
#Une règle de décision basée sur un seuil de risque a été mise en place. Plutôt que de choisir un seuil arbitraire, une approche d’optimisation du profit a été adoptée.
#Les résultats montrent que :
#Le seuil initial de 10% était trop conservateur.
#Le seuil optimal est d’environ 16,7%.
#Ce seuil permet de maximiser le profit total (≈ 1,58 milliard).
#Le projet met en évidence l’importance d’intégrer modélisation statistique et analyse économique dans la prise de décision bancaire.


# exportons la dat apour version power bi

df.to_csv(r"C:\Users\HP\OneDrive - Institut National de Statistique et d'Economie Appliquee\Bureau\credit_scoring_results.csv", index=False)

# maintenat on veux visualiser les seuils et leur profits dans powerbi donc :
threshold_results = []

for s in seuils :
    decision = np.where(df["PD"]<s,"ACCEPTED","REFUSED")

    profit = np.where(
        (decision=="ACCEPTED")&(df["TARGET"]==0), 10000,
        np.where(
            (decision=="ACCEPTED")&(df["TARGET"]==1), -50000,
            np.where(
                (decision=="REFUSED")&(df["TARGET"]==0), -5000, 0
            )
        )
    ).sum()

    profits.append(profit)

    threshold_results.append({
        "threshold": s,
        "total_profit": profit
    })

threshold_df = pd.DataFrame(threshold_results)
threshold_df.to_csv(r"C:\Users\HP\OneDrive - Institut National de Statistique et d'Economie Appliquee\Bureau\threshold_profit.csv", index=False)