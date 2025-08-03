import pandas as pd
from mlxtend.frequent_patterns import  apriori, fpgrowth, association_rules

from src.PreprocessingForRulesMining import basket

#Apriori
frequent_itemsets_ap = apriori(basket, min_support=0.02, use_colnames=True)
rules_ap = association_rules(frequent_itemsets_ap, metric="confidence", min_threshold=0.5)
rules_ap['method'] = "Apriori"

#FP-growth
frequent_itemsets_fp = fpgrowth(basket, min_support=0.02, use_colnames=True)
rules_fp = association_rules(frequent_itemsets_fp, metric="confidence", min_threshold=0.5)
rules_fp['method'] = 'FP-Growth'

#combing and sorting
rules_all = pd.concat([rules_ap, rules_fp])
top_rules = rules_all.sort_values(by='lift', ascending=False).head(5)

print(top_rules[['method', 'antecedents', 'consequents', 'support', 'confidence', 'lift']])

rules_df = rules_all