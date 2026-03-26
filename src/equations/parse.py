import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from copy import deepcopy
from typing import Generator
from more_itertools import locate

class StateID:
	def __init__(self,ID:str,eventKey:list[str],covIntervals:list[str],int2jct:dict[str,list[str]],dr:list[list[int]],V:list[list[int]],pseudoEvents:list[str],pseudoExt:list[tuple[int,int,int]],pseudoV:list[tuple[int,int,int,str]]) -> None:
		self.ID = ID #stateID
		self.eventKey = eventKey #number to subevents conversion
		self.dr = dr #connections by extension
		self.Vlist = V #connections by splicing
		self.covIntervals = covIntervals #intervals between each event to calculate coverage
		self.int2jct = int2jct #dictionary connecting covInterval to junctions 
		self.pseudoExt = pseudoExt # states connected by each pseudo-event and critTau associated with exiting the pseudo-state.
		self.pseudoV = pseudoV
		self.pseudoEvents = pseudoEvents #pseudo-event number to subevents
	
	def plot(self):
		# Generate a plot of state connections
		newG = nx.DiGraph()
		for i in range(0,len(self.dr)):
			newG.add_edge(self.dr[i][0],self.dr[i][1])
		for i in range(0,len(self.Vlist)):
			newG.add_edge(self.Vlist[i][0],self.Vlist[i][1])
		
		pos = nx.spectral_layout(newG) # type: ignore
		nx.draw(newG, pos, cmap=plt.get_cmap('jet'), node_size = 500, with_labels=True)	#type: ignore
		plt.show()
	
	def Vmatrix(self) -> None:
		# Generate lambda matrix from list
		Mat = np.zeros((len(self.eventKey),len(self.eventKey)),dtype=int)
		for y in self.Vlist:
			Mat[y[0],y[1]] = y[2] #row holds parent, column holds descendent, value is V
		# Save matrix as part of self
		self.Vmat = Mat
		
		# Calculate identity values for matrix
		Eye = list()
		for x in Mat:
			Eye.append(list(x[np.nonzero(x)]))
		self.Veye:list[list[int]] = Eye
	
	def pVmatrix(self) -> None:
		n_P = len(self.pseudoEvents)
		self.pVeye:list[list[int]] = [[] for _ in range(n_P)] # list of lambda for each pseudo-event (Veye)
		self.pMat = np.zeros((n_P,n_P),dtype=int) #matrix of pseudo-event to pseudo-event slicing
		for x in self.pseudoV:
			self.pVeye[x[0]].append(x[2])
			if x[3] == 's': # add splicing events to pMat
				self.pMat[x[0]][x[1]] = x[2]
	
	def enterJump(self) -> None:
		# Prints descendents <- parents from splicing/clevage
		Vmat_t = np.transpose(self.Vmat)
		for i in range(0,len(self.eventKey)):
			print(i,'<-',np.nonzero(Vmat_t[i])[0])
	
	def exitJump(self) -> None:
		# prints parent -> descendents from splicing/clevage
		for i in range(0,len(self.eventKey)):
			print(i, '->',np.nonzero(self.Vmat[i])[0] )
	
	def coverageCalc(self,critID:list[str],stateEvents:list["State"],pseudoEvents:list["State"]) -> None:
		# Get index to convert tau to crit tau.
		tauLocation = list(locate(critID, lambda x: (x == "T" or x == "C"))) 
		self.tau2crit = {0: 0}
		crit2tau = {0:0}
		for i in range(len(tauLocation)):
			self.tau2crit[i+1] = tauLocation[i]
			crit2tau[tauLocation[i]] = i+1

		# Find all mature states:
		self.mRNA = []
		self.intermediate = []
		for i in range(len(stateEvents)):
			if any(s.status == 'u' and s.type == 'c' for s in stateEvents[i].subevents): # mRNA was cleaved
				if all(s.status != 'e' for s in stateEvents[i].subevents): # Nothing can still be spliced.
					self.mRNA.append(i)
				else:
					self.intermediate.append(i)

		# Find terminal states:
		self.terminal_states = []
		for i in range(len(self.eventKey)):
			if self.eventKey[i][-1] == 'e':
				self.terminal_states.append(i)

		# Calculate downstream coverage for each subevent
		covMinus = [ [] for _ in range(len(critID))]
		altCovMinus = [ [] for _ in range(len(critID))]
		allMature = []
		allStates = [ [i for i in range(len(stateEvents))] for _ in range(len(critID))]
		for i in range(len(stateEvents)): # loop through all states (no pseudo-states)
			for x in covMinus[stateEvents[i].time:]:
				x.append(i)
			for s in stateEvents[i].subevents: # check subevents in each state
				if s.status == 'u': 
					if s.type == 'c': # if cleaved, add to minus for all downstream of start/stop critID
						allMature.append(i) # add to list of cleaved states
						for x in covMinus[s.start:]:
							x.append(i)
						break # after cleavage site, don't need to check for other downstream coverage
					# if state is used, add to interval
					for x in covMinus[s.start:s.stop]:
						x.append(i)
					for x in altCovMinus[s.start:s.stop]:
						x.append(i)
		# remove all covMinus states from states
		self.allMature = allMature
		self.covMinus = []
		self.nascentMinusCov = [ [] for _ in range(len(critID))]
		self.nascentAddCov = deepcopy(allStates)
		self.matureAddCov = [[] for _ in range(len(critID))]
		self.intermediateAddCov = [[] for _ in range(len(critID))]
		totalAddCov = deepcopy(allStates)
		for i in range(len(critID)):
			self.covMinus.append(list(set(covMinus[i])))
			for j in set(covMinus[i]): # totalAddCov
				totalAddCov[i].remove(j)
			for j in set(covMinus[i] + allMature): #nascent
				self.nascentAddCov[i].remove(j)
			for j in set(altCovMinus[i] + allMature):
				self.nascentMinusCov[i].append(j)
			for j in totalAddCov[i]:
				if j in self.mRNA:
					self.matureAddCov[i].append(j)
				elif j in self.intermediate:
					self.intermediateAddCov[i].append(j)
		# Pseudo-Coverage (WORK IN PROGRESS)
		pseudoCov = [ [] for _ in range(len(critID))]
		for i in range(len(pseudoEvents)):
			t = int(pseudoEvents[i].time + 0.5)
			assert t == pseudoEvents[i].time + 0.5 #check to make sure no rounding errors in converting to int.
			for x in pseudoCov[self.tau2crit[crit2tau[t]-1]:t]:
				x.append(i)
		self.pseudoCov = pseudoCov

		# Junctional Coverage
		fID = list(locate(critID, lambda x: x == 'F')) 
		tID = list(locate(critID, lambda x: x == 'T')) 
		cID = list(locate(critID, lambda x: x == 'C'))

		# Find predicted number of exon-exon junctions:
		jID = [i for i in self.ID.split('J')[1:]] # Get list of all junctions
		
		junctCov:dict[str,list[str]] = {}
		# Pre-allocate empty lists for each junctional coverage
		for i in range(len(fID)):
			junctCov['F'+str(i)] = []
		for i in range(len(tID)):
			junctCov['T'+str(i)] = []
		for i in range(len(cID)):
			junctCov['C'+str(i)] = []
		for i in range(len(jID)):
			junctCov['J'+jID[i]] = []
		
		for i in range(len(stateEvents)): # Loop through all states
			# Mature mRNA
			if any(s.status == 'u' and s.type == 'c' for s in stateEvents[i].subevents):
				if i not in self.mRNA: # Only want to look for final mRNA molecules
					continue
				for j in range(len(jID)): #Loop through junctions
					localstart = fID[int(jID[j].split('_')[0])]
					localstop = tID[int(jID[j].split('_')[1])]
					if any(s.status == 'u' and s.start == localstart and s.stop == localstop for s in stateEvents[i].subevents):
						junctCov['J'+jID[j]].append('M'+str(i)) 
						
				# NOTE: CHECK THIS PART
				for s in stateEvents[i].subevents:
					if s.status != 'i': # Skip regions that have been removed
						continue
					if s.type == 'c': # If cleavage event
						if not any((x.status == 'u' and x.type == 's' and x.start<=s.stop<=x.stop) or (x.status == 'u' and x.type == 'c' and x.start<=s.stop) for x in stateEvents[i].subevents): # site is spliced out or cleaved out
							for j in range(len(cID)): # Loop through all C
								if s.stop == cID[j]:
									junctCov['C'+str(j)].append('M'+str(i))
									break
					else: # splicing event
						if not any((x.status == 'u' and x.type == 's' and x.start<=s.start<=x.stop) or (x.status == 'u' and x.type == 'c' and x.start<=s.start) for x in stateEvents[i].subevents): # site is spliced out or cleaved out
							for j in range(len(fID)):
								if s.start == fID[j]:
									junctCov['F'+str(j)].append('M'+str(i))
									break 
						if not any((x.status == 'u' and x.type == 's' and x.start<=s.stop<=x.stop) or (x.status == 'u' and x.type == 'c' and x.start<=s.stop) for x in stateEvents[i].subevents): # site is spliced out or cleaved out
							for j in range(len(tID)): # Loop through all T
								if s.stop == tID[j]:
									junctCov['T'+str(j)].append('M'+str(i))
									break

			else: # Nascent
				# Check if state is in any junction
				for j in range(len(jID)): # Loop through all junctions
					localstart = fID[int(jID[j].split('_')[0])]
					localstop = tID[int(jID[j].split('_')[1])]
					if any(s.status == 'u' and s.start == localstart and s.stop == localstop for s in stateEvents[i].subevents):
						junctCov['J'+jID[j]].append('N'+str(i)) # exon-exon junction
				# Check if state spans a 5' splice 
				for j in range(len(fID)): # Loop through all F
					if any(s.status == 'e' and s.type == 's' and s.start == fID[j] for s in stateEvents[i].subevents):
						junctCov['F'+str(j)].append('N'+str(i))
				# Check if state spans a 3' splice site
				for j in range(len(tID)): # Loop through all T
					if any(s.status == 'e' and s.type == 's' and s.stop == tID[j] for s in stateEvents[i].subevents):
						junctCov['T'+str(j)].append('N'+str(i))
				# Check if state spans a cleavage site
				for j in range(len(cID)): # Loop through all T
					if any(s.status == 'e' and s.type == 'c' and s.start == cID[j] for s in stateEvents[i].subevents):
						junctCov['C'+str(j)].append('N'+str(i))
		
		for j in range(len(fID)):
			temp = []
			for x in jID:
				if j == int(x.split('_')[0]):
					temp.append(int(x.split('_')[1]))
			localT = tID[min(temp)]

			temp = (-1,len(critID)+1)
			for i in range(len(pseudoEvents)):
				if any(s.status == 'u' and s.type == 'c' for s in pseudoEvents[i].subevents) :
					continue
				else: # Nascent
					for s in pseudoEvents[i].subevents:
						if s.status != 'p':
							continue

						if s.type == 's' and s.start == fID[j]:
							if s.stop < temp[1]: # Pick the first junction event
								temp = (i,s.stop)
						if s.type == 'c' and fID[j] < s.stop < localT:
							if s.stop < temp[1]:
								temp = (i,s.stop)
			if temp[0] != -1:
				junctCov['F'+str(j)].append('P'+str(temp[0]))
				
		# Save final result		
		self.junctions = junctCov

		# Find which positions may inform on junctional status
		junctReport:dict[str,list[list[list[int]]]] = {'J'+j:[[[],[],[]] for _ in critID] for j in jID}
		
		# Find the time for each junction AND the time of the next downstream junction that does not conflict with current junction
		jct_start = np.array([fID[int(jct.split('_')[0])] for jct in jID])
		jct_stop = np.array([tID[int(jct.split('_')[1])] for jct in jID])
		
		# Find the stop times for each state
		state_time_bounds = list(set([x.time for x in stateEvents]))
		state_time_bounds.sort()
		state_time_bounds.append(max(state_time_bounds)+1)

		# Find subvent index for each junction:
		jct_to_subevent:list[int] = []
		for j in range(len(jID)):
			found_jct = False
			for i,x in enumerate(stateEvents[0].subevents):
				if x.start == jct_start[j] and x.stop == jct_stop[j]:
					jct_to_subevent.append(i)
					found_jct = True
					break
			if not found_jct:
				raise Exception(f'Unable to find junction J{jID[j]}')

		for i,x in enumerate(stateEvents): # Loop through all states
			state_start = x.time
			state_stop = state_time_bounds[state_time_bounds.index(state_start)+1]

			# Loop through all junctions
			for j,subevent_idx in enumerate(jct_to_subevent):
				# Determine splicing status of junction j
				if (x.subevents[subevent_idx].status == 'e'): status_idx = 0
				elif (x.subevents[subevent_idx].status == 'i'): status_idx = 1
				elif (x.subevents[subevent_idx].status == 'u'): status_idx = 2
				else: continue

				# Determine if state x is cleaved upstream of junction j
				if any([s.start < jct_stop[j] for s in x.subevents if s.type == 'c' and s.status == 'u']):
					continue

				# Determine in which intervals state x reports on junction j
				for t in range(len(critID)):
					if t < jct_stop[j]: continue # interval t is before junction j is eligable
					elif t >= state_stop: continue # states can only apply if the interval is before their end time
					elif t >= state_start and any([s.status == 'u' for s in x.subevents for s in x.subevents if s.type == 'c']): 
						# NOTE: This may be covered by the previous condition.
						continue # interval is after used cleavage site
					elif any(s.start <= t < s.stop for s in x.subevents if s.type == 's' and s.status == 'u'):
						continue # State has spliced out the current interval
					elif any(s.start <= jct_stop[j] < s.stop for s in x.subevents if s.type == 's' and s.status == 'u'):
						continue # State spliced out the 3' splice site of junction j
					# Check if all intervening introns are spliced (i.e. t is after junction becomes eligable & junction starts after jct ends)
					elif any([s.status == 'e' for s,k in zip(x.subevents,np.logical_and(t>=jct_stop, jct_start>=jct_stop[j])) if k]): 
						# NOTE: any will return False if the list is empty
						continue
					else: junctReport['J'+jID[j]][t][status_idx].append(i)
					
		self.junctReport = junctReport

class Subevent:
	def __init__(self, start:int, stop:int, type:str, v:int, status:str = 'n'):
		self.start = start # CritID coordinate for begining of event
		self.stop = stop # CritID coordinate for end of event
		self.type = type # Event type ("s" = splicing or "c" = cleavage)
		self.v = v # Lambda number for event (starting with 1)
		self.status = status # "n" = noneligable, "e" = eligable, "u" = used, "i" = invalid, "j" = invalid while noneligable, "p" = extending into eligable, "q" = extending into ineligable
	
	# Functions required for networkx operation
	def __lt__(self, other:"Subevent") -> bool:
		return self.stop < other.stop or self.start < other.start
	def __eq__(self, other:"Subevent") -> bool:
		return self.start == other.start and self.stop == other.stop and self.type == other.type
	def __repr__(self) -> str:
		return "Subevent(" + str(self.start) + "," + str(self.stop) + "," + str(self.type) + "," + str(self.status) + ")"
	# Check if states are mutually exclusive (conflicting i.e. overlapping)
	def isConflicting(self, other:"Subevent") -> bool:
		# The following are conflicting events:
		# self.type == 'c' and other.type == 'c' # both are cleavage events
		# self.start == other.start # share 5' end
		# self.stop == other.stop # share 3' end
		# self.start <= other.start <= self.stop # event removes 5' ss
		# self.start <= other.stop <= self.stop # event removes 3' ss
		# self.type == 'c' and self.start < other.stop # cleave removed downstream 3' splice site
		return (self.type == 'c' and other.type == 'c') or (self.start <= other.start <= self.stop) or (self.start <= other.stop <= self.stop) or (self.type == 'c'  and self.start < other.stop)
		#return (self.type == 'c' and other.type == 'c') or ((self.start <= other.start <= self.stop) or (self.start <= other.stop <= self.stop) or (other.start < self.start < other.stop)) or (self.type == 'c' and (self.start < other.start))

class State:
	def __init__(self, subevents:list[Subevent], time:float, merge_c_states:bool = True) -> None:
		self.subevents = subevents # list of all possible subevents
		self.time = time # Coordinate when this state is accessible
		self.merge_c_states = merge_c_states

	def __hash__(self) -> int:
		return self.__repr__().__hash__()
	def __repr__(self) -> str:
		return "".join([s.status for s in self.subevents])
	def __eq__(self, other:"State") -> bool:
		return self.subevents == other.subevents

	def triggerSubevent(self, index:int) -> tuple["State",float]:
		""" returns a new State with the subevent triggered """
		newState = deepcopy(self) #create new state
		if newState.subevents[index].status != 'e': raise Exception('ineligable subevent') #splicing/clevage are eligable
		newState.subevents[index].status = 'u'
		for s in newState.subevents:
			if newState.subevents[index] != s and newState.subevents[index].isConflicting(s):
				#if newState.subevents[index].stop >= s.stop: #passed ineligable event
				if self.merge_c_states and newState.subevents[index].type == 'c': # if used event is cleavage
					s.status = 'i' # switch directly to ineligable
				elif newState.time >= s.stop:# and newState.subevents[index].type == 's':
					s.status = 'i' #Set all subevents that conflict the current subevent to 'i'	
				#elif any([x.isConflicting(s) and x.status == 'p' for x in newState.subevents]): #check if s is conflicting with p (then go to q)
				elif newState.time + 0.5 == s.stop:# and newState.subevents[index].type == 's':
					s.status = 'q' # actively extending through the state
				elif newState.subevents[index].stop < s.stop:
					s.status = 'j' #Still need to extend through the state
				else:
					raise Exception('invalid subevent')
		return newState, self.subevents[index].v #return State and lambda assocaited with the subevent
	def triggerPseudo(self,index:int) -> tuple["State",float]:
		newState = deepcopy(self) #create new state
		assert newState.subevents[index].status == 'n' or newState.subevents[index].status == 'j' #extension
		for s in filter(lambda x: ((x.status == 'n') or (x.status == 'j')) and x.stop == newState.subevents[index].stop,newState.subevents[index :]): #exten to next eligable state
			if s.status == "n":
				s.status = "p" #set states to pseudo-state
			else:
				assert s.status == "j"
				s.status = "q"
			newState.time = s.stop - 0.5 #update time window
			#newState.subevents[index].status = "e"
		return newState, -1*newState.time #return State and time window (negative to differentiate from lambda)
	def triggerExtension(self,index:int) -> tuple["State",float]:
		newState = deepcopy(self) #create new state
		assert newState.subevents[index].status == 'p' or newState.subevents[index].status == 'q' #extension
		for s in filter(lambda x: (x.status == 'p' or x.status == 'q') and x.stop == newState.subevents[index].stop,newState.subevents[index :]): #exten to next eligable state
			if s.status == 'p':
				s.status = "e" #set states to eligable
			else:
				assert s.status == 'q'
				s.status = "i"
			newState.time = s.stop #update time window
			#newState.subevents[index].status = "e"
		return newState, -1*newState.time #return State and time window (negative to differentiate from lambda)
	@property
	def descendents(self) -> Generator[tuple["State",float],None,None]:
		#first make descendents from eligable subevents
		for eligable in locate(self.subevents, lambda s: s.status == "e"):
			yield self.triggerSubevent(eligable)
		p = list(filter(lambda x: (x[1].status == "p") or (x[1].status == "q"), enumerate(self.subevents))) # type: ignore
		n = list(filter(lambda x: (x[1].status == "n") or (x[1].status == "j"), enumerate(self.subevents))) # type: ignore
		# Then make descendents from extension (if possible)
		if len(p) > 0: # check if there are unused p
			yield self.triggerExtension(p[0][0])
		elif len(n) > 0: #only use n extensions if there are no p left
			yield self.triggerPseudo(n[0][0])


def stateParse(ID:str, simpleID:bool = False, showPlot:bool = False, merge_cps:bool = True) -> StateID:
	# Function that parses the  into a updated StateID, state key, DR list, and lambda list
	
	# Identify junctions and sort (order matters)
	junctionID = []
	for y in ID.split("J")[1:]:
		temp = y.split("_")
		junctionID.append([int(temp[0]), int(temp[1])])
	junctionID.sort(key=lambda x: (x[1],x[0]))

	# Locate all critical points
	critID = list(filter(lambda x: not x.isnumeric(), ID.split("J")[0]))
	critID.insert(0,'') # Offset is necessary to calculate upstream of first event

	fID = list(locate(critID, lambda x: x == "F")) # Location of all F
	tID = list(locate(critID, lambda x: x == "T")) # Location of all T
	cID = list(locate(critID, lambda x: x == "C")) # Location of all C

	# Create new state id
	numberedID = [] # ( Event (F0), placement of event (with offset)) )
	numberedID.append(('',0))
	for i in range(len(fID)):
		temp = ('F' + str(i),fID[i])
		numberedID.append(temp)
	for i in range(len(tID)):
		temp = ('T' + str(i),tID[i])
		numberedID.append(temp)
	for i in range(len(cID)):
		temp = ('C' + str(i),cID[i])
		numberedID.append(temp)
	numberedID.sort(key=lambda x: x[1]) 

	# Find coverage intervals
	covIntervals:list[str] = [] # [F0, F0T0, ...]
	int2jct:dict[str,list[str]] = {} # {F0T0 : [F0,T0,J0_0]}
	for i in range(1,len(numberedID)):
		covIntervals.append(numberedID[i-1][0]+numberedID[i][0])
		temp = []
		if numberedID[i-1][0] == '':
			int2jct[numberedID[i-1][0]+numberedID[i][0]] = []
		elif numberedID[i-1][0][0] == 'F':
			temp.append(numberedID[i-1][0])
		
		if numberedID[i][0][0] == 'T':
			temp.append(numberedID[i][0])
			for x in junctionID:
				if str(x[1]) == numberedID[i][0][1:]:
					temp.append('J'+str(x[0])+'_'+str(x[1]))
		elif numberedID[i][0][0] == 'C':
			temp.append(numberedID[i][0])
		int2jct[numberedID[i-1][0]+numberedID[i][0]] = temp
	
	# Write final state ID
	newID = ''
	for x in numberedID:
		newID += x[0]
	for y in junctionID:
		newID = newID + "J" + str(y[0]) + "_" + str(y[1])


	n_V_s = len(junctionID) #number of splicing events
	n_V_c = len(cID) #number of clevage events

	V:list[Subevent] = [] #Define list of all subevents
	for i in range(0,n_V_s): #First add splicing events
		V.append(Subevent(fID[junctionID[i][0]],tID[junctionID[i][1]],'s',i+1))
	for i in range(0,n_V_c): #Next add clevage events
		V.append(Subevent(cID[i],cID[i],'c',i+n_V_s+1,))
	V.sort(key=lambda x: (x.stop,x.start)) #Needed to prevent misordering of event tau

	G = nx.DiGraph()
	newStates = [State(V,0,merge_cps)] #First state has all subevents accessible and a time window of 0 (immediately accessible)
	while len(newStates): 
		for d in newStates[0].descendents:
			G.add_edge(newStates[0], d[0], weight= d[1]) #adds a row/column to the matrix with the new connection
			newStates.append(d[0])
		newStates = newStates[1:] 

	# Convert DiGraph to Numpy Array with correct index
	Mat = nx.to_numpy_array(G) # rows hold parents, columns hold descendents
	
	counter = list(range(0,len(list(G.nodes))))
	idx = []
	temp = np.transpose(Mat) #rows hold descendents, columns hold their parents
	while len(counter) > 0:
		for i in range(0,len(counter)):
			if np.all(temp[i] == 0): #no parents left
				idx.append(counter.pop(i)) #remove ith term from counter and add to idx
				temp = np.delete(np.delete(temp,i,0),i,1) #remove row and column from temp
				break
	
	# Reindex Mat 
	Mat = Mat[:,idx][idx,:]

	# Get list of Events for each state
	temp = []
	temp2 = []
	for n in G:
		temp.append(n.__repr__())
		temp2.append(n)
	fulleventKey:list[str] = [temp[i] for i in idx ]
	fullStateEvents:list[str] = [temp2[i] for i in idx]

	# Convert critical point coordinates into tau
	tauID = tID + cID #time points where need to switch to new tau 
	tauID.sort()

	# Find all pseudo-states
	pseudo = []
	fixed = []
	for i in range(len(fulleventKey)):
		if 'p' in fulleventKey[i] or 'q' in fulleventKey[i]: # find pesudo-states
			pseudo.append(i)
		else:
			fixed.append(i)
	
	# Create new matrix with all values
	newMat = Mat[:,fixed][fixed,:]
	pseudoExt:list[tuple[int,int,int]] = []
	pseudoV:list[tuple[int,int,int,str]] = []
	eState, nState, tau  = 0,0,0 #needed to prevent error message
	for i in pseudo: # i is parent
		for j in range(len(fulleventKey)):
			if Mat[i][j] < 0: # i -> j
				eState = j
				tau = Mat[i][j]
			if Mat[j][i] < 0: # j -> i
				nState = j
			if Mat[i][j] > 0: # i jumps to j
				if j in fixed: # splices to mRNA
					pseudoV.append((pseudo.index(i),-1*fixed.index(j),int(Mat[i][j]),'c'))
				elif j in pseudo: # splices to pesudo State
					pseudoV.append((pseudo.index(i),pseudo.index(j),int(Mat[i][j]),'s'))
				else:
					print('error')
		# replace connection of n -> p -> e with n -> e
		newMat[fixed.index(nState)][fixed.index(eState)] = tau
		# record identity of n and e as tuple. 
		pseudoExt.append((fixed.index(nState),fixed.index(eState),tauID.index(-1*tau)+1)) # critTau0 is entering. Saving exiting critTau.

	# Get shifted event keys:
	eventKey = [fulleventKey[i] for i in fixed ]
	stateEvents = [fullStateEvents[i] for i in fixed]
	pseudoEventKey = [fullStateEvents[i] for i in pseudo]
	pseudoEvents:list[str] = [fulleventKey[i] for i in pseudo]

	# Generate DR and V lists
	dr:list[list[int]] = [] #State 0 is entered with dr_0
	V_list:list[list[int]] = []
	for i in range(len(newMat)):
		for j in range(len(newMat)):
			if newMat[i][j] < 0: # extension
				t = tauID.index(-1*newMat[i][j]) + 1 #tau = 0 is entering
				dr.append([i,j,t])
			elif newMat[i][j] > 0: # splicing/clevage
				V_list.append([i,j,int(newMat[i][j])])
	

	# Assemble all components into output file
	output = StateID(newID,eventKey,covIntervals,int2jct,dr, V_list,pseudoEvents,pseudoExt,pseudoV)

	if not simpleID:
		output.coverageCalc(critID,stateEvents,pseudoEventKey)
		output.Vmatrix()
		output.pVmatrix()
	if showPlot:
		output.plot()
	return output