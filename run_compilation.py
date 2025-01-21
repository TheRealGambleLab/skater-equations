import yaml
import logging
import argparse

from pathlib import Path

from src.equations.compile import compile

def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--event')
	parser.add_argument('--simple',action='store_true')
	parser.add_argument('--config',required=False)
	parser.add_argument('--function_directory',required=False) # NEED TO ADD DEFAULT PATHING TO SAVE FUNCTIONS IN ~/.config/skater_functions/
	parser.add_argument('--write_event',action='store_true')
	args = parser.parse_args()
	
	write_event = args.write_event
	if args.function_directory:
		function_dir = Path(args.function_directory)
	elif args.config:
		with open(args.config,'r') as file:
			config = yaml.safe_load(file)
		function_dir = Path(config['files']['function_directory'])
		write_event = config['files']['write_events']
	else:
		raise TypeError('Need to provide function directory or config path')

	logger = logging.getLogger(__name__)
	hdr = logging.StreamHandler()
	fmt = logging.Formatter('%(asctime)s\t%(message)s','%Y-%m-%d %H:%M:%S')
	
	hdr.setFormatter(fmt)
	logger.addHandler(hdr)
	logger.setLevel('DEBUG')
	
	print(compile(args.event,function_dir,write_event,args.simple))

if __name__ == '__main__':
	main()