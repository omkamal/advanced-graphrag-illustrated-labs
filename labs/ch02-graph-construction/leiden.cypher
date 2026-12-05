// 1) project the saved property graph into memory
MATCH (s:__Entity__)-[r]->(t:__Entity__)
RETURN gds.graph.project('clinicalGraph', s, t,
  {}, { undirectedRelationshipTypes: ['*'] });

// 2) run Leiden, write community IDs + keep the hierarchy
CALL gds.leiden.write('clinicalGraph', {
  writeProperty: 'communityId',
  includeIntermediateCommunities: true,  // Level 0/1/2 ...
  maxLevels: 10, gamma: 1.0, randomSeed: 19
})
YIELD communityCount, modularity, ranLevels;
