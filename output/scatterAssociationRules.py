import matplotlib.pyplot as plt
from src.associationRules import rules_df

plt.figure(figsize=(10,6))

plt.scatter(rules_df['support'], rules_df['confidence'],
            s=rules_df['lift']*20, alpha=0.6, edgecolors='k', c='teal')

plt.title('Association Rules: Support vs Confidence(Size ∝ Lift)')
plt.xlabel('Support')
plt.ylabel('Confidence')

top5 = rules_df.sort_values(by='lift', ascending=False).head(5)
for _, row in top5.iterrows():
    plt.annotate(', '.join(list(row['antecedents'])) + '->' + ', '.join(list(row['consequents'])),
                 (row['support'], row['confidence']),
                 textcoords="offset points", xytext=(5,5), ha='left', fontsize=8)

plt.grid(True)
plt.show()