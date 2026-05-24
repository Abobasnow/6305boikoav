import asyncio
from metetl.cli import parse_args
from metetl.analysis import prepare_download_json, run_analysis
from metetl.images.processing import process_images
from metetl.logging_config import setup_logger

logger = setup_logger()


def main():
    args = parse_args()

    if args.command == 'prepare':
        logger.info(f"prepare: csv={args.csv}, output={args.output}, num={args.num}")
        prepare_download_json(args.csv, args.output, num_items=args.num)

    elif args.command == 'process':
        logger.info(f"process: input={args.input}, output={args.output}, num={args.num}")
        asyncio.run(process_images(args.input, args.output, num=args.num))

    elif args.command == 'analyze':
        logger.info(f"analyze: csv={args.csv}, output={args.output_dir}")
        run_analysis(args.csv, args.output_dir)


if __name__ == "__main__":
    main()