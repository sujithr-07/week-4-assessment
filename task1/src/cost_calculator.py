def estimate_cost(input_tokens, output_tokens,
                  price_in, price_out):

    input_cost = input_tokens * price_in / 1_000_000
    output_cost = output_tokens * price_out / 1_000_000

    return input_cost + output_cost


daily_chats = 1000
days = 30

monthly_input = daily_chats * 1500 * days
monthly_output = daily_chats * 400 * days

cost = estimate_cost(
    monthly_input,
    monthly_output,
    0.30,
    2.50
)

print("Monthly Input Tokens:", monthly_input)
print("Monthly Output Tokens:", monthly_output)
print("Monthly Cost: $", cost)