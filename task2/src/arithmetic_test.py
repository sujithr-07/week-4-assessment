quantity = 48
price = 125
discount = 15
tax = 8

original = quantity * price
discount_amount = original * discount / 100
discounted = original - discount_amount
tax_amount = discounted * tax / 100

final_amount = discounted + tax_amount

print("Original price:", original)
print("Discount:", discount_amount)
print("Tax:", tax_amount)
print("Final amount:", final_amount)