// Transactional email. Production sends through Postmark; here every send is
// recorded in `outbox` so tests can assert on it.

export const outbox = [];

export function sendEmail({ to, template, data }) {
  if (!to) throw new Error(`sendEmail(${template}): missing recipient`);
  outbox.push({ to, template, data, sentAt: Date.now() });
}

export function clearOutbox() {
  outbox.length = 0;
}
