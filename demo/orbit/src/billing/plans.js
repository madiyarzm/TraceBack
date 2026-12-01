export const PLANS = {
  free:    { name: 'Free',    seatPriceCents: 0,    maxSeats: 3 },
  starter: { name: 'Starter', seatPriceCents: 800,  maxSeats: 10 },
  team:    { name: 'Team',    seatPriceCents: 1500, maxSeats: 200 },
};

const BY_PRICE = {
  price_starter_monthly: 'starter',
  price_team_monthly: 'team',
};

/** Stripe price id → our plan key, or null for prices we don't sell anymore. */
export function planFor(priceId) {
  return BY_PRICE[priceId] ?? null;
}
