"""Fork the latest PPO model and train versus MaxDamage with soft action-level tactics."""

import asyncio

import train_selection_reward as selection_runner


DEFAULT_LOAD_MODEL = "models/selection_reward_55000.pt"
DEFAULT_SAVE_MODEL = "models/action_tactics.pt"


async def main(parallel_battles=20, battles=5000, *, load_model=DEFAULT_LOAD_MODEL,
               save_model=DEFAULT_SAVE_MODEL, checkpoint_every=1000, seed=42,
               action_tactics_strength=1.0):
    """Retain all existing terminal, turn, and team-selection rewards."""
    return await selection_runner.main(
        parallel_battles=parallel_battles, battles=battles,
        load_model=load_model, save_model=save_model,
        checkpoint_every=checkpoint_every, seed=seed,
        action_tactics_strength=action_tactics_strength,
        trainer_name="train_action_tactics")


def build_parser():
    parser = selection_runner.build_parser()
    parser.description = __doc__
    parser.set_defaults(load_model=DEFAULT_LOAD_MODEL, save_model=DEFAULT_SAVE_MODEL)
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.parallel_battles < 1 or args.battles < 1 or args.checkpoint_every < 0:
        parser.error("battle counts must be positive; checkpoint-every must be nonnegative")
    asyncio.run(main(**vars(args)))
